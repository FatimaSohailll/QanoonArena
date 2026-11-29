"""Analysis of validated formal runs; scoring and CIs stay owned by the harness."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import contextlib
import csv
import io
import json
import math
import re
from statistics import mean
from unittest.mock import patch

from .common import VERSIONS, config, resolve, save_json
from .evaluation import completed, formal_dir, local_path


def formal_data(group, split, cfg=None):
    receipts = completed(group, split, cfg)
    messages, scores = [], []
    for receipt in receipts:
        with local_path(receipt["messages"]).open() as f:
            messages.extend(json.loads(line) for line in f if line.strip())
        manifest = json.loads(local_path(receipt["manifest"]).read_text())
        if "score" in manifest["summary"]:
            scores.append(dict(group=group, version=receipt["version"], seed=receipt["seed"],
                               score=manifest["summary"]["score"]))
    return receipts, messages, scores


def training_cost(training_info, receipts, cfg):
    """Attribute single-GPU retained stage time only to the matching final adapter."""
    if not training_info:
        return None, "Training GPU hours unavailable: no reports/train_info.json supplied."
    path = resolve(training_info)
    try:
        info = json.loads(path.read_text())
        stage = json.loads((path.parent / "dpo_complete.json").read_text())
        if info["base_model"] != cfg["model"]["base_model"] or info["config"] != cfg:
            raise ValueError("Training configuration differs from evaluation.")
        a2 = [r for r in receipts if r["version"].endswith("A2")]
        if not a2 or any(r["adapter_files"] != stage["adapter_sha256"] for r in a2):
            raise ValueError("Training completion hashes do not match the evaluated adapter.")
        seconds = [float(info["training_time_seconds"][key]) for key in ("sft", "dpo")]
        if any(not math.isfinite(n) or n < 0 for n in seconds):
            raise ValueError("Invalid training durations.")
        return sum(seconds) / 3600, (
            "A2 hours are retained SFT + DPO stage time on the training notebook's single GPU. "
            "The same trained adapter is shared by M0A2 and M2A2; do not add its cost twice. "
            "Work lost after a checkpoint is not measured by the training notebook.")
    except (OSError, ValueError, KeyError, TypeError):
        return None, "Training GPU hours unavailable: missing/inconsistent training metadata or adapter completion hashes."


def harness_summary(group, split, receipts):
    """Use the unchanged harness summarizer on exactly the selected official rows."""
    from harness import summarize

    selected = {}
    for receipt in receipts:
        with local_path(receipt["csv"]).open(newline="") as f:
            rows = list(csv.DictReader(f))
        version = receipt["version"]
        selected.setdefault(f"{version[:2]}+{version[2:]}", {})[receipt["seed"]] = rows
    stream = io.StringIO()
    # Only select inputs; the original bootstrap/scoring calculations are untouched.
    with patch.object(summarize, "load", return_value=selected), contextlib.redirect_stdout(stream):
        summarize.main(["--group", group, "--split", split])
    return stream.getvalue()


def parse_summary(text):
    """Read the harness's printed estimates, not a replacement scoring implementation."""
    values, effects = {}, {}
    number = r"[+-]?\d+(?:\.\d+)?"
    triples = re.compile(rf"({number})\s*\[\s*({number}),\s*({number})\]")
    for line in text.splitlines():
        version = re.match(r"^(M[02])\+(A[02])\s+", line)
        if version:
            match = triples.search(line[version.end():])
            if not match:
                raise ValueError("Harness summary format is unclear; no confidence intervals were invented.")
            values[version[1] + version[2]] = [float(x) for x in match.groups()]
        effect = re.match(rf"^(memory effect \(M2\)|training effect \(A2\)|interaction):\s*({number}) points, 95% CI \[({number}),\s*({number})\]", line)
        if effect:
            effects[effect[1]] = [float(x) for x in effect.groups()[1:]]
    if set(values) != set(VERSIONS) or len(effects) != 3:
        raise ValueError("Incomplete harness summary; cannot plot a full four-version comparison.")
    return values, effects


def plot_intervals(path, values, effects):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 9))
    for ax, entries, title in ((axes[0], values, "Score: harness mean and 95% bootstrap CI"),
                                (axes[1], effects, "Memory, training, and interaction: 95% bootstrap CI")):
        for i, (name, (point, low, high)) in enumerate(entries.items()):
            ax.bar(i, point, color="#087f73" if ax is axes[0] else "#3b73b9", alpha=.8)
            ax.vlines(i, low, high, color="#102f43", linewidth=2)
            ax.hlines([low, high], i - .07, i + .07, color="#102f43", linewidth=2)
        ax.set_xticks(range(len(entries)), list(entries))
        ax.set_ylabel("Score points")
        ax.set_title(title)
        ax.axhline(0, color="#8899aa", linewidth=.7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def report(group, split, training_info=None):
    cfg = config()
    receipts, messages, scores = formal_data(group, split, cfg)
    expected = len(VERSIONS) * len(cfg["seeds"])
    directory = formal_dir(group, split) / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    hours, note = training_cost(training_info, receipts, cfg)
    lines = [f"# {group}: {split} evaluation", "", f"Completed runs: **{len(receipts)}/{expected}**.", "",
             "| Version | Completed seeds | Score (mean of saved manifests) | Tokens/message | Mean latency (ms) | Training GPU hours |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    costs = []
    for version in VERSIONS:
        traces = [m for m in messages if m["version"] == version]
        seeds = [r["seed"] for r in receipts if r["version"] == version]
        scored = [r["score"] for r in scores if r["version"] == version]
        tokens = mean(m["prompt_tokens"] + m["completion_tokens"] for m in traces) if traces else None
        latency = mean(m["latency_ms"] for m in traces) if traces else None
        gpu = 0.0 if version.endswith("A0") else hours
        costs.append(dict(version=version, seeds=seeds, score=mean(scored) if scored else None,
                          tokens_per_message=tokens, mean_latency_ms=latency, training_gpu_hours=gpu))
        display = lambda x: f"{x:.3f}" if x is not None else "unavailable"
        lines.append(f"| {version} | {', '.join(map(str, seeds)) or 'not run'} | "
                     f"{display(costs[-1]['score'])} | {display(tokens)} | {display(latency)} | {display(gpu)} |")
    lines += ["", note, "", "A0 training cost is zero additional assignment fine-tuning; backbone pretraining is excluded."]
    summary_file = directory / "harness_summary.txt"
    plot_file = directory / "comparison_ci.png"
    if len(receipts) == expected and all(r["n_gold"] for r in receipts):
        if len({r["inputs"]["questions"] for r in receipts}) != 1:
            raise ValueError("Completed runs use different question files; cannot compare them.")
        text = harness_summary(group, split, receipts)
        values, effects = parse_summary(text)
        summary_file.write_text(text, encoding="utf-8")
        plot_intervals(plot_file, values, effects)
        lines += ["", "## Harness comparison", "", "```text", text.rstrip(), "```", "",
                  "Positive memory/training effects indicate improvement; positive interaction indicates an additional "
                  "benefit from combining them. An interval crossing zero does not establish a clear direction.", "",
                  "The confidence-interval plot uses estimates printed by harness.summarize. The cost table and "
                  "dashboard show saved per-run manifest scores; the harness summary applies its own shared "
                  "baseline-token convention when aggregating across seeds."]
    else:
        # Do not leave a previous report's scored comparison beside a now-incomplete matrix.
        for stale in (summary_file, plot_file):
            stale.unlink(missing_ok=True)
        lines += ["", "Full score/effect confidence intervals are pending: complete all runs with gold answers. "
                  "Secret questions without gold still produce complete predictions and traces; official scoring is pending."]
    lines += ["", "The separate memory-change experiment is not implemented or included in these results."]
    output = "\n".join(lines) + "\n"
    (directory / "analysis.md").write_text(output, encoding="utf-8")
    save_json(directory / "costs.json", costs)
    print(output)
    from . import dashboard

    dashboard.main(["--group", group, "--split", split, "--source", "formal"])
    return directory
