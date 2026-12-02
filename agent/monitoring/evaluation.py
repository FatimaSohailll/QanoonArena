"""Formal evaluations: unchanged harness results plus per-message monitoring."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import argparse
import csv
import hashlib
import json
import shutil
import uuid
import zipfile
from unittest.mock import patch

from .common import OUTPUT, VERSIONS, adapter_for, cli, config, resolve, save_json, seed_value
from .tracer import MessageTracer, MonitoredAgent

MESSAGE_FIELDS = {
    "trace_id", "run_id", "group_id", "version", "seed", "question_id", "question_type",
    "memory_read_output", "retrieved_document_ids", "retrieved_documents", "final_answer",
    "cited_sections", "cite_flags", "prompt_tokens", "completion_tokens", "latency_ms", "status",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_hash():
    files = [ROOT / "agent" / name for name in ("__init__.py", "graph.py", "cite_check.py")]
    files += sorted((ROOT / "agent" / "memory").rglob("*.py"))
    files += sorted((ROOT / "harness").glob("*.py"))
    files += [ROOT / "agent" / "monitoring" / name for name in ("tracer.py", "common.py", "evaluation.py")]
    h = hashlib.sha256()
    for path in files:
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def formal_dir(group, split):
    if not group.isalnum():
        raise ValueError("Group ID must contain only letters and digits.")
    if split not in ("dev", "test"):
        raise ValueError("Formal evaluations use dev or test; smoke is a separate regression check.")
    return OUTPUT / "evaluations" / group / split


def stem_for(group, version, split, seed):
    return f"{group}_{version[:2]}+{version[2:]}_{split}_s{seed}"


def receipt_path(group, version, split, seed):
    return formal_dir(group, split) / f"{version}_s{seed}.json"


def question_set(cfg, split, questions=None):
    from harness.evaluate import SPLIT_FILES, load_sessions

    if split == "test" and not questions:
        raise ValueError("Secret evaluations require --questions pointing to the released JSONL file.")
    if split == "dev" and questions:
        raise ValueError("Practice questions come from the harness dev mapping; omit --questions.")
    path = resolve(questions) if questions else ROOT / cfg["paths"]["data_dir"] / SPLIT_FILES[split]
    rows = load_sessions(split, str(path), cfg)
    if not rows:
        raise ValueError("Question file contains no conversations.")
    ids = set()
    for row in rows:
        if row.get("type") not in {"T1", "T2", "T3", "T4", "T5"}:
            raise ValueError(f"Missing/unclear T1–T5 type in {row.get('session_id')}; ask the owner.")
        sid = row.get("session_id")
        if not sid or sid in ids or not row.get("turns"):
            raise ValueError("Conversation IDs must be unique and each conversation must contain messages.")
        ids.add(sid)
        if any(not isinstance(t.get("user"), str) for t in row["turns"]):
            raise ValueError(f"Missing user message in {sid}.")
    return path, rows


def fingerprints(cfg, path, adapter):
    from harness.common import config_hash, file_hash

    return dict(config=config_hash(cfg), corpus=file_hash(ROOT / cfg["paths"]["corpus_dir"]),
                questions=digest(path), source=source_hash(), adapter=file_hash(adapter) if adapter else "none")


def local_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Evaluation artifact path escapes the repository.")
    return path


def validate_receipt(receipt, expected_inputs=None):
    """Check immutable artifacts and one-to-one prediction/message/span coverage."""
    from harness.common import read_jsonl
    from harness.trace_export import check_file

    try:
        if expected_inputs is not None and receipt["inputs"] != expected_inputs:
            return False
        if receipt["version"] != "M0A0":
            base = json.loads(receipt_path(receipt["group"], "M0A0", receipt["split"], receipt["seed"]).read_text())
            if receipt["inputs"]["baseline_manifest"] != digest(local_path(base["manifest"])):
                return False
        for name, checksum in receipt["artifact_hashes"].items():
            path = local_path(name)
            if not path.is_file() or digest(path) != checksum:
                return False
        manifest = json.loads(local_path(receipt["manifest"]).read_text())
        if manifest["backend"] != "hf" or manifest["run_id"] != receipt["run_id"]:
            return False
        if manifest["n_sessions"] != receipt["n_sessions"]:
            return False
        preds = read_jsonl(local_path(receipt["predictions"]))
        messages = read_jsonl(local_path(receipt["messages"]))
        expected = [tuple(x) for x in receipt["turns"]]
        if [(p["session_id"], p["turn"]) for p in preds] != expected:
            return False
        if [(m["session_id"], m["turn"]) for m in messages] != expected:
            return False
        for pred, message in zip(preds, messages):
            if not MESSAGE_FIELDS <= message.keys() or message["status"] != "ok":
                return False
            if (message["version"], message["seed"], message["run_id"], message["group_id"]) != (
                    receipt["version"], receipt["seed"], receipt["run_id"], receipt["group"]):
                return False
            if message["question_type"] != receipt["question_types"][message["session_id"]]:
                return False
            if (message["final_answer"], message["prompt_tokens"], message["completion_tokens"],
                message["latency_ms"], message["retrieved_document_ids"]) != (
                    pred["answer"], pred["tokens_in"], pred["tokens_out"], pred["latency_ms"], pred["retrieved"]):
                return False
        spans, errors = check_file(local_path(receipt["native_trace"]))
        roots = [s for s in spans if s["name"] == "turn"]
        if errors or [(s["attributes"]["session_id"], s["attributes"]["turn"]) for s in roots] != expected:
            return False
        if any(s["run_id"] != receipt["run_id"] for s in spans):
            return False
        if receipt["n_gold"]:
            with local_path(receipt["csv"]).open(newline="") as f:
                if len(list(csv.DictReader(f))) != receipt["n_gold"]:
                    return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def completed(group, split, cfg=None):
    from harness.common import config_hash, file_hash

    cfg = cfg or config()
    current = dict(config=config_hash(cfg), source=source_hash(),
                   corpus=file_hash(ROOT / cfg["paths"]["corpus_dir"]))
    found = []
    for version in VERSIONS:
        for seed in cfg["seeds"]:
            path = receipt_path(group, version, split, seed)
            try:
                receipt = json.loads(path.read_text())
                if (receipt["group"], receipt["version"], receipt["seed"], receipt["split"]) != (group, version, seed, split):
                    continue
                if any(receipt["inputs"].get(k) != v for k, v in current.items()):
                    continue
                if validate_receipt(receipt):
                    found.append(receipt)
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return found


def archive_prior(cfg, group, version, split, seed):
    """Move prior bytes intact out of the active results/trace directories."""
    stem = stem_for(group, version, split, seed)
    results = ROOT / cfg["paths"]["results_dir"]
    paths = [results / f"{stem}{suffix}" for suffix in (".json", ".csv", ".pred.jsonl")]
    paths += list((ROOT / cfg["paths"]["traces_dir"]).glob(f"{stem}_*.jsonl"))
    paths += list((formal_dir(group, split) / "messages").glob(f"{version}_s{seed}_*.jsonl"))
    paths += [receipt_path(group, version, split, seed)]
    archive = OUTPUT / "archive" / group / split / uuid.uuid4().hex
    for path in paths:
        if path.is_file():
            destination = archive / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), destination)
    if archive.exists():
        print(f"Archived prior artifacts unchanged: {archive.relative_to(ROOT)}")


def run_evaluation(group, version, seed, split="dev", adapter_path="", questions=None, force=False):
    cfg = config()
    formal_dir(group, split)
    seed = seed_value(cfg, seed)
    adapter = adapter_for(version, adapter_path)
    if adapter is False:
        return None
    if adapter:
        adapter_cfg = json.loads((Path(adapter) / "adapter_config.json").read_text())
        if adapter_cfg.get("base_model_name_or_path") != cfg["model"]["base_model"]:
            raise ValueError("Adapter backbone does not match the harness base_model; use the final matching A2 export.")
    question_path, rows = question_set(cfg, split, questions)
    inputs = fingerprints(cfg, question_path, adapter)
    path = receipt_path(group, version, split, seed)
    if version != "M0A0":
        baseline = receipt_path(group, "M0A0", split, seed)
        try:
            base = json.loads(baseline.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"Run M0A0 seed {seed} on {split} first to establish the baseline.") from exc
        base_inputs = {**inputs, "adapter": "none"}
        if not validate_receipt(base, base_inputs):
            raise ValueError(f"Baseline for seed {seed} is incomplete/outdated; rerun M0A0 first.")
        inputs["baseline_manifest"] = digest(local_path(base["manifest"]))
    if path.is_file() and not force:
        try:
            receipt = json.loads(path.read_text())
            if validate_receipt(receipt, inputs):
                print(f"REUSE {version} seed {seed}: complete matching results and traces.")
                return receipt
        except ValueError:
            pass
    import agent
    from agent.graph import HAVE_LANGGRAPH
    from harness import evaluate

    if not HAVE_LANGGRAPH:
        raise ModuleNotFoundError("Formal evaluations require LangGraph; install the repository requirements.")
    archive_prior(cfg, group, version, split, seed)
    original_builder = agent.build_agent
    writer = native = None

    def build(memory="M0", backend=None, adapter_path=None, seed=None, tracer=None, cfg=None):
        nonlocal writer, native
        native = tracer
        print(f"Evaluating {version} seed {seed}: {cfg['model']['base_model']} (hf)", flush=True)
        base = original_builder(memory, "hf", adapter_path, seed, tracer, cfg)
        message_path = formal_dir(group, split) / "messages" / f"{version}_s{seed}_{tracer.run_id}.jsonl"
        writer = MessageTracer(version, seed, "hf", split, path=message_path)
        return MonitoredAgent(base, writer, version, seed, adapter_path,
                              {s["session_id"]: s["type"] for s in rows}, split)

    args = argparse.Namespace(group=group, memory=version[:2], adapter=version[2:], adapter_path=adapter,
                              backend="hf", split=split, questions=str(question_path), seed=seed, limit=0, quiet=False)
    try:
        # No config/path/scoring patches: the original evaluator owns results/ and traces/.
        with patch.object(agent, "build_agent", build):
            manifest = evaluate.run(args)
    finally:
        try:
            if writer:
                writer.close()
        finally:
            if native is not None and not native._f.closed:
                native.close()
    stem = stem_for(group, version, split, seed)
    result_dir = ROOT / cfg["paths"]["results_dir"]
    files = dict(manifest=result_dir / f"{stem}.json", predictions=result_dir / f"{stem}.pred.jsonl",
                 native_trace=ROOT / cfg["paths"]["traces_dir"] / f"{manifest['run_id']}.jsonl", messages=writer.path)
    n_gold = sum(bool(t.get("gold")) for s in rows for t in s["turns"])
    if n_gold:
        files["csv"] = result_dir / f"{stem}.csv"
    receipt = dict(group=group, version=version, seed=seed, split=split, run_id=manifest["run_id"],
                   inputs=inputs, n_sessions=len(rows), n_gold=n_gold,
                   adapter_files={p.name: digest(p) for p in Path(adapter).iterdir()
                                  if p.name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")}
                   if adapter else {},
                   turns=[[s["session_id"], i] for s in rows for i in range(1, len(s["turns"]) + 1)],
                   question_types={s["session_id"]: s["type"] for s in rows},
                   **{key: str(fp.relative_to(ROOT)) for key, fp in files.items()},
                   artifact_hashes={str(fp.relative_to(ROOT)): digest(fp) for fp in files.values()})
    if not validate_receipt(receipt, inputs):
        raise ValueError("Evaluation outputs failed completeness checks; this run is not marked complete.")
    save_json(path, receipt)
    print(f"COMPLETE {version} seed {seed}: {len(receipt['turns'])} answers and matching traces.")
    return receipt


def package(group, split):
    cfg = config()
    receipts = completed(group, split, cfg)
    expected = len(VERSIONS) * len(cfg["seeds"])
    if len(receipts) != expected:
        raise ValueError(f"Cannot package an incomplete matrix: {len(receipts)}/{expected} runs complete.")
    from harness import trace_export

    trace_export.main(["--group", group, "--split", split])
    bundle = ROOT / "submission" / f"{group}_traces_{split}.jsonl.gz"
    paths = {bundle}
    for receipt in receipts:
        paths.update(local_path(name) for name in receipt["artifact_hashes"])
        paths.add(receipt_path(group, receipt["version"], split, receipt["seed"]))
    report_dir = formal_dir(group, split) / "reports"
    paths.update(p for p in report_dir.rglob("*") if p.is_file())
    paths.update(p for p in (ROOT / "dashboard").glob(f"{group}_hf_{split}.*") if p.is_file())
    destination = formal_dir(group, split) / f"{group}_{split}_evaluation.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, str(path.relative_to(ROOT)))
    print(f"Saved archive: {destination.relative_to(ROOT)}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "status", "report", "package"):
        p = sub.add_parser(command)
        p.add_argument("--group", required=True)
        p.add_argument("--split", choices=("dev", "test"), default="dev")
        if command == "run":
            p.add_argument("--version", choices=VERSIONS, required=True)
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--adapter-path", default="")
            p.add_argument("--questions")
            p.add_argument("--force", action="store_true")
        if command == "report":
            p.add_argument("--training-info", help="Existing reports/train_info.json from A2 training")
    args = parser.parse_args()
    if args.command == "run":
        run_evaluation(args.group, args.version, args.seed, args.split, args.adapter_path, args.questions, args.force)
    elif args.command == "status":
        cfg = config()
        found = {(r["version"], r["seed"]) for r in completed(args.group, args.split, cfg)}
        for version in VERSIONS:
            for seed in cfg["seeds"]:
                print(f"{version} seed {seed}: {'complete' if (version, seed) in found else 'not complete'}")
        print(f"{len(found)}/{len(VERSIONS) * len(cfg['seeds'])} runs complete.")
    elif args.command == "report":
        from .evaluation_report import report

        report(args.group, args.split, args.training_info)
    else:
        package(args.group, args.split)


if __name__ == "__main__":
    raise SystemExit(cli(main))
