"""Shared monitoring configuration and validation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import argparse
import json
import sys

VERSIONS = ("M0A0", "M2A0", "M0A2", "M2A2")
OUTPUT = ROOT / "agent" / "monitoring" / "artifacts"


def config():
    from harness.common import load_config

    cfg = load_config(ROOT / "harness" / "config.yaml")
    required = {
        "model": ("base_model", "load_in_4bit"),
        "retrieval": ("method", "top_k", "chunk_chars", "bm25_k1", "bm25_b"),
        "paths": ("corpus_dir", "data_dir", "results_dir", "traces_dir"),
        "decoding": ("temperature", "top_p", "max_new_tokens"),
        "context": ("max_prompt_tokens", "memory_budget_tokens", "window_turns"),
        "scoring": ("weights", "regression_tolerance"),
    }
    for section, keys in required.items():
        for key in keys:
            if cfg.get(section, {}).get(key) is None:
                raise ValueError(f"Harness config is missing {section}.{key}; ask the owner to clarify.")
    if not cfg.get("seeds"):
        raise ValueError("Harness seeds are missing; ask the owner to clarify.")
    if cfg["retrieval"]["method"] != "bm25":
        raise ValueError("Unclear retrieval method; ask the owner before proceeding.")
    return cfg


def resolve(path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def sessions(cfg, split):
    from harness.evaluate import SPLIT_FILES, load_sessions

    if split not in SPLIT_FILES:
        raise ValueError(f"No harness question file mapping for {split!r}; ask the owner.")
    path = ROOT / cfg["paths"]["data_dir"] / SPLIT_FILES[split]
    rows = load_sessions(split, str(path), cfg)
    for row in rows:
        if row.get("type") not in {"T1", "T2", "T3", "T4", "T5"}:
            raise ValueError(f"Missing/unclear question type in {row.get('session_id')}; ask the owner.")
    return rows


def seed_value(cfg, seed):
    value = cfg["seeds"][0] if seed is None else seed
    if value not in cfg["seeds"]:
        raise ValueError(f"Seed must be one of the harness seeds: {cfg['seeds']}.")
    return value


def adapter_for(version, path):
    if version not in VERSIONS:
        raise ValueError(f"Version must be one of {VERSIONS}.")
    if version.endswith("A0"):
        if path:
            raise ValueError(f"{version} uses the base model; leave --adapter-path empty.")
        return None
    if not path:
        print(f"SKIP {version}: A2 adapter is not available; supply --adapter-path when training finishes.")
        return False
    folder = resolve(path)
    weights = (folder / "adapter_model.safetensors", folder / "adapter_model.bin")
    if not (folder / "adapter_config.json").is_file() or not any(p.is_file() for p in weights):
        print(f"SKIP {version}: no complete PEFT adapter at {folder} (config and weights required).")
        return False
    return str(folder)


def arguments(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--version", choices=VERSIONS, required=True)
    p.add_argument("--seed", type=int, help="Default: first seed from harness/config.yaml")
    p.add_argument("--adapter-path", default="", help="Repo-relative PEFT adapter directory; empty for A0")
    p.add_argument("--backend", choices=("hf", "mock"), default="hf")
    p.add_argument("--split", choices=("smoke", "dev"), default="smoke",
                   help="Temporary default: smoke; filenames come from harness.evaluate")
    return p


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def cli(main):
    try:
        return main() or 0
    except Exception as exc:
        # Avoid echoing service error bodies, which can contain credentials.
        if isinstance(exc, (ValueError, FileNotFoundError, ModuleNotFoundError)):
            message = str(exc)
        else:
            message = f"{type(exc).__name__}; inspect the runtime/model setup and retry."
        print(f"FAIL: {message}", file=sys.stderr)
        return 1
