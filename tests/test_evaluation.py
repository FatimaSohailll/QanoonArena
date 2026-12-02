"""Isolated real-harness integration with a deterministic fixture backend, no model/API."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import contextlib
import copy
import io
import json
import tempfile
import types
import unittest
import zipfile
from unittest.mock import patch

import yaml

import agent
from harness import common as harness_common, evaluate, summarize, trace_export
from harness.backends import MockBackend

from agent.monitoring import common, dashboard, evaluation, evaluation_report, tracer


class FixtureBackend(MockBackend):
    """Only used in temporary tests, never available as a production CLI backend."""
    name = "hf"

    def __init__(self):
        self.calls = 0
        self.fail = False

    def generate(self, messages, seed):
        self.calls += 1
        if self.fail:
            raise RuntimeError("fixture generation failure")
        return super().generate(messages, seed)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = copy.deepcopy(harness_common.load_config())
        self.backend = FixtureBackend()
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for module in (common, evaluation, evaluation_report, dashboard, tracer,
                       harness_common, evaluate, summarize, trace_export):
            self.stack.enter_context(patch.object(module, "ROOT", self.root))
        output = self.root / "agent/monitoring/artifacts"
        for module in (common, evaluation, dashboard, tracer):
            self.stack.enter_context(patch.object(module, "OUTPUT", output))
        self.stack.enter_context(patch.object(evaluation, "source_hash", return_value="fixture-source"))
        self.stack.enter_context(patch.object(agent, "make_backend", return_value=self.backend))
        self.stack.enter_context(patch.object(tracer, "secret", return_value=None))
        self.output = io.StringIO()
        self.stack.enter_context(contextlib.redirect_stdout(self.output))
        self.stack.enter_context(contextlib.redirect_stderr(self.output))
        # The page template remains the actual repository template, not fixture markup.
        self.assertTrue(dashboard.TEMPLATE.is_file())
        (self.root / "harness").mkdir()
        (self.root / "harness/config.yaml").write_text(yaml.safe_dump(self.cfg))
        corpus = self.root / self.cfg["paths"]["corpus_dir"]
        corpus.mkdir(parents=True)
        (corpus / "statutes.jsonl").write_text(json.dumps(dict(doc_id="PPC-302", title="Fixture provision",
            text="Fixture provision for Section 302.", section="302", act="Pakistan Penal Code")) + "\n")
        data = self.root / self.cfg["paths"]["data_dir"]
        data.mkdir(parents=True)
        gold = dict(answer_keywords=["302"], citations=["PPC-302"], abstain=False, memory_dependent=False)
        self.sessions = [dict(session_id="FIX-T1-1", type="T1", turns=[dict(user="Section 302 PPC?", gold=gold)]),
                         dict(session_id="FIX-T3-1", type="T3", turns=[
                             dict(user="My neighbour is involved in a Section 302 case.", gold=None),
                             dict(user="What does Section 302 say?", gold={**gold, "memory_dependent": True})])]
        self.dev = data / evaluate.SPLIT_FILES["dev"]
        self.dev.write_text("".join(json.dumps(row) + "\n" for row in self.sessions))
        self.adapter = self.root / "adapters/sft_dpo"
        self.adapter.mkdir(parents=True)
        (self.adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": self.cfg["model"]["base_model"]}))
        (self.adapter / "adapter_model.safetensors").write_bytes(b"unit fixture, not model weights")

    def run_one(self, version="M0A0", seed=None, split="dev", questions=None, force=False):
        return evaluation.run_evaluation("G06", version, seed or self.cfg["seeds"][0], split,
            str(self.adapter) if version.endswith("A2") else "", questions, force)

    def matrix(self, split="dev", questions=None):
        return [self.run_one(v, seed, split, questions) for v in common.VERSIONS for seed in self.cfg["seeds"]]

    def test_same_answers_scoring_and_original_destinations(self):
        receipt = self.run_one()
        self.assertEqual(self.backend.calls, 3, "Monitoring must not generate a second answer")
        self.assertTrue(evaluation.validate_receipt(receipt))
        manifest = json.loads((self.root / receipt["manifest"]).read_text())
        self.assertTrue(receipt["manifest"].startswith(self.cfg["paths"]["results_dir"] + "/"))
        self.assertTrue(receipt["native_trace"].startswith(self.cfg["paths"]["traces_dir"] + "/"))
        self.assertEqual(manifest["config_hash"], harness_common.config_hash(self.cfg))
        messages = harness_common.read_jsonl(self.root / receipt["messages"])
        self.assertEqual(messages[0]["memory_read_output"]["memory_text"], "")
        self.assertTrue(messages[-1]["memory_read_output"]["memory_text"])
        self.assertTrue(all("cite_flags" in m for m in messages))
        args = types.SimpleNamespace(group="CONTROL", memory="M0", adapter="A0", adapter_path=None,
                                     backend="hf", split="dev", questions=None,
                                     seed=self.cfg["seeds"][0], limit=0, quiet=True)
        plain = evaluate.run(args)
        for key, value in manifest["summary"].items():
            if not key.startswith("latency"):
                self.assertEqual(value, plain["summary"][key])
        plain_preds = harness_common.read_jsonl(self.root / self.cfg["paths"]["results_dir"] /
            f"CONTROL_M0+A0_dev_s{self.cfg['seeds'][0]}.pred.jsonl")
        self.assertEqual([m["final_answer"] for m in messages], [p["answer"] for p in plain_preds])

    def test_resume_and_archive_corrupt_trace(self):
        first = self.run_one()
        self.assertEqual(self.run_one()["run_id"], first["run_id"])
        self.assertEqual(self.backend.calls, 3)
        path = self.root / first["messages"]
        path.write_text(path.read_text() + "broken partial line\n")
        broken = path.read_bytes()
        self.assertFalse(evaluation.validate_receipt(first))
        second = self.run_one()
        self.assertTrue(evaluation.validate_receipt(second))
        self.assertEqual(self.backend.calls, 6)
        archived = list((common.OUTPUT / "archive").rglob(path.name))
        self.assertTrue(any(p.read_bytes() == broken for p in archived))

    def test_code_change_invalidates_resume(self):
        self.run_one()
        with patch.object(evaluation, "source_hash", return_value="changed-source"):
            self.assertEqual(evaluation.completed("G06", "dev"), [])
            self.run_one()
        self.assertEqual(self.backend.calls, 6)

    def test_failure_is_not_complete_and_can_restart(self):
        self.backend.fail = True
        with self.assertRaisesRegex(RuntimeError, "fixture generation failure"):
            self.run_one()
        self.assertEqual(evaluation.completed("G06", "dev"), [])
        self.backend.fail = False
        self.assertTrue(evaluation.validate_receipt(self.run_one()))
        self.assertTrue(list((common.OUTPUT / "archive").rglob("*.jsonl")))

    def test_missing_adapter_baseline_and_invalid_seed(self):
        self.assertIsNone(evaluation.run_evaluation("G06", "M0A2", self.cfg["seeds"][0]))
        self.assertEqual(self.backend.calls, 0)
        with self.assertRaisesRegex(ValueError, "first"):
            self.run_one("M2A0")
        with self.assertRaisesRegex(ValueError, "Seed must"):
            self.run_one(seed=-1)
        with self.assertRaisesRegex(ValueError, "incomplete matrix"):
            evaluation.package("G06", "dev")

    def test_baseline_rerun_invalidates_dependent_runs(self):
        self.run_one()
        receipt = self.run_one("M2A0")
        self.assertTrue(evaluation.validate_receipt(receipt))
        manifest = self.root / receipt["manifest"]
        before = manifest.read_bytes()
        # Force a different baseline run ID even when fixture runs occur in the same second.
        with patch.object(evaluate.time, "strftime", return_value="new-baseline"):
            self.run_one(force=True)
        self.assertFalse(evaluation.validate_receipt(receipt))
        self.assertEqual(manifest.read_bytes(), before)

    def test_full_matrix_reports_ci_costs_and_byte_identical_zip(self):
        receipts = self.matrix()
        self.assertEqual(len(evaluation.completed("G06", "dev")), 12)
        self.assertEqual(self.backend.calls, 36)
        before = {name: (self.root / name).read_bytes() for r in receipts for name in r["artifact_hashes"]}
        training = self.root / "training/reports"
        training.mkdir(parents=True)
        (training / "train_info.json").write_text(json.dumps(dict(base_model=self.cfg["model"]["base_model"],
            config=self.cfg, training_time_seconds=dict(sft=3600, dpo=1800))))
        (training / "dpo_complete.json").write_text(json.dumps(dict(adapter_sha256=receipts[-1]["adapter_files"])))
        reports = evaluation_report.report("G06", "dev", str(training / "train_info.json"))
        costs = json.loads((reports / "costs.json").read_text())
        self.assertEqual([c["training_gpu_hours"] for c in costs], [0, 0, 1.5, 1.5])
        self.assertTrue((reports / "comparison_ci.png").is_file())
        self.assertIn("interaction", (reports / "harness_summary.txt").read_text())
        html = (self.root / "dashboard/G06_hf_dev.html").read_text()
        payload = json.loads(html.split('<script id="monitoring-data" type="application/json">')[1].split('</script>')[0])
        self.assertEqual(len(payload["traces"]), 36)
        self.assertEqual(len(payload["scores"]), 12)
        archive = evaluation.package("G06", "dev")
        with zipfile.ZipFile(archive) as z:
            for name, contents in before.items():
                self.assertEqual(z.read(name), contents)
                self.assertEqual((self.root / name).read_bytes(), contents)
            self.assertTrue(any(name.startswith("submission/") for name in z.namelist()))
            self.assertIn("dashboard/G06_hf_dev.html", z.namelist())
            self.assertIn("dashboard/G06_hf_dev.png", z.namelist())
            self.assertIn("dashboard/G06_hf_dev.md", z.namelist())

    def test_secret_without_gold_has_predictions_and_no_fabricated_score(self):
        with self.assertRaisesRegex(ValueError, "require --questions"):
            self.run_one(split="test")
        secret = self.root / "released_questions.jsonl"
        rows = copy.deepcopy(self.sessions)
        for row in rows:
            for turn in row["turns"]:
                turn.pop("gold", None)
        secret.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.matrix("test", str(secret))
        receipts, messages, scores = evaluation_report.formal_data("G06", "test")
        self.assertEqual((len(receipts), len(messages), len(scores)), (12, 36, 0))
        reports = evaluation_report.report("G06", "test")
        self.assertFalse((reports / "comparison_ci.png").exists())
        self.assertIn("official scoring is pending", (reports / "analysis.md").read_text())
        self.assertTrue(evaluation.package("G06", "test").is_file())

    def test_langfuse_export_failure_keeps_single_local_record_per_answer(self):
        class Remote:
            def start_as_current_observation(self, **kwargs):
                raise RuntimeError("fixture remote failure")
            def flush(self):
                raise RuntimeError("fixture flush failure")
        sdk = types.SimpleNamespace(Langfuse=lambda **kwargs: Remote())
        with patch.object(tracer, "secret", return_value="fixture-secret"), patch.dict("sys.modules", {"langfuse": sdk}):
            receipt = self.run_one()
        self.assertTrue(evaluation.validate_receipt(receipt))
        self.assertEqual(self.backend.calls, 3)
        self.assertNotIn("fixture-secret", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()
