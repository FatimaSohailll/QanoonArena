"""Read saved official runs for the static dashboard, without model calls."""
import csv
import json
from statistics import mean

from harness.metrics import aggregate

from .common import VERSIONS


def load_results(root, group, split, cfg):
    runs = {version: {} for version in VERSIONS}
    records = {version: [] for version in VERSIONS}
    for version in VERSIONS:
        config_id = f"{version[:2]}+{version[2:]}"
        for seed in cfg["seeds"]:
            stem = root / cfg["paths"]["results_dir"] / f"{group}_{config_id}_{split}_s{seed}"
            manifest_path = stem.with_suffix(".json")
            csv_path = stem.with_suffix(".csv")
            if not manifest_path.is_file() or not csv_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = dict(group_id=group, config=config_id, seed=seed, split=split, backend="hf")
            if any(manifest.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Run metadata does not match dashboard selection: {manifest_path.name}")
            with csv_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if not rows:
                continue
            predictions_path = stem.with_suffix(".pred.jsonl")
            predictions = None
            if predictions_path.is_file():
                predictions = {}
                with predictions_path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        pred = json.loads(line)
                        key = pred["session_id"], int(pred["turn"])
                        if key in predictions:
                            raise ValueError(f"Duplicate prediction in {predictions_path.name}: {key}")
                        predictions[key] = pred
            seen = set()
            for row in rows:
                key = row["session_id"], int(row["turn"])
                if key in seen:
                    raise ValueError(f"Duplicate scored turn in {csv_path.name}: {key}")
                seen.add(key)
                if any(str(row.get(field)) != str(value) for field, value in expected.items() if field != "backend"):
                    raise ValueError(f"Scored turn metadata does not match {csv_path.name}")
                if predictions is not None and key not in predictions:
                    raise ValueError(f"Missing prediction in {predictions_path.name}: {key}")
                pred = predictions[key] if predictions is not None else None
                records[version].append(dict(
                    version=version, seed=seed, status="ok",
                    prompt_tokens=int(row["tokens_in"]), completion_tokens=int(row["tokens_out"]),
                    latency_ms=int(row["latency_ms"]),
                    cited_sections=pred["answer"]["citations"] if pred else None,
                    retrieved_documents=pred["retrieved"] if pred else None,
                ))
            runs[version][seed] = rows
    weights = cfg["scoring"]["weights"]
    baseline = runs["M0A0"]
    base_tokens = mean(aggregate(rows, weights)["tokens_per_turn"] for rows in baseline.values()) if baseline else None
    scores = []
    if base_tokens is not None:
        for version, seeds in runs.items():
            for seed, rows in seeds.items():
                scores.append(dict(version=version, seed=seed,
                                   score=aggregate(rows, weights, base_tokens)["score"]))
    return records, scores
