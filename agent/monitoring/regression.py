"""Run the full smoke set with the original harness evaluator and scoring."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import argparse
import copy
import json
from unittest.mock import patch

from .common import OUTPUT, adapter_for, arguments, cli, config, save_json, seed_value, sessions
from .tracer import MessageTracer, MonitoredAgent


def main():
    p = arguments(__doc__)
    p.add_argument("--group", required=True, help="Your assignment group ID")
    args = p.parse_args()
    if not args.group.isalnum():
        raise ValueError("--group must contain only letters and digits.")
    cfg = config()
    seed = seed_value(cfg, args.seed)
    adapter = adapter_for(args.version, args.adapter_path)
    if adapter is False:
        return
    rows = sessions(cfg, args.split)
    if args.split == "smoke" and len(rows) != 30:
        raise ValueError(f"Expected 30 smoke conversations; found {len(rows)}. Ask the owner to clarify.")
    import agent
    from agent.graph import HAVE_LANGGRAPH
    from harness import evaluate
    from harness.common import config_hash

    if not HAVE_LANGGRAPH:
        raise ModuleNotFoundError("LangGraph is required in the existing .venv.")
    original_builder = agent.build_agent
    run_cfg = copy.deepcopy(cfg)
    # Harness outputs also stay inside our monitoring directory. Corpus/data,
    # controls, model, retrieval, and scoring remain those of the harness config.
    run_cfg["paths"]["results_dir"] = str((OUTPUT / "harness_results" / args.backend).relative_to(ROOT))
    run_cfg["paths"]["traces_dir"] = str((OUTPUT / "harness_spans" / args.backend).relative_to(ROOT))
    writer = None

    def build(*pos, **kw):
        nonlocal writer
        print(f"Loading {cfg['model']['base_model']} ({args.backend}) for {args.version}, seed {seed}.", flush=True)
        base = original_builder(*pos, **kw)
        writer = MessageTracer(args.version, seed, args.backend, args.split)
        return MonitoredAgent(base, writer, args.version, seed, adapter,
                              {s["session_id"]: s["type"] for s in rows}, args.split)

    ns = argparse.Namespace(group=args.group, memory=args.version[:2], adapter=args.version[2:],
                            adapter_path=adapter, backend=args.backend, split=args.split,
                            questions=None, seed=seed, limit=0, quiet=False)
    try:
        # Scoped in-process integration only; no source files are edited.
        with patch.object(agent, "build_agent", build), patch.object(evaluate, "load_config", return_value=run_cfg):
            manifest = evaluate.run(ns)
    finally:
        if writer:
            writer.close()
    if not manifest.get("summary") or "score" not in manifest["summary"]:
        raise ValueError("Harness evaluation returned no score; previous score was not changed.")
    score = manifest["summary"]["score"]
    path = OUTPUT / "scores" / args.backend / args.split / f"{args.group}_{args.version}_s{seed}.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    fingerprint = config_hash(cfg)
    comparable = previous is not None and previous.get("config_hash") == fingerprint
    print(f"{args.version} seed {seed} ({args.backend}, {args.split}): score {score:.2f}")
    if comparable:
        drop = previous["score"] - score
        print(f"Previous score: {previous['score']:.2f}; drop: {drop:.2f} points.")
        if drop > cfg["scoring"]["regression_tolerance"]:
            print(f"WARNING: score dropped by {drop:.2f} points (allowed {cfg['scoring']['regression_tolerance']}).")
    else:
        print("No comparable saved score yet; recording this run as the reference.")
    save_json(path, dict(version=args.version, seed=seed, group=args.group, backend=args.backend,
                         split=args.split, config_hash=fingerprint, score=score, summary=manifest["summary"],
                         run_id=manifest["run_id"], previous_score=previous["score"] if comparable else None))
    print(f"Saved score: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    raise SystemExit(cli(main))
