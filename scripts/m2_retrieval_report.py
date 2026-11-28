"""Does the right law reach the model? M0 vs M2 (hint off) vs M2 (hint on).

Runs question files through the real LangGraph agent with the mock model (no GPU) and,
for every graded turn, checks:
  - retrieved : a gold document is among the retriever's top-k hits
  - in prompt : every gold evidence quote survives into the prompt sent to the model
  - mem tok   : tokens of memory text placed in the prompt
Mock answers are not real answers, so this measures retrieval and cost only, not accuracy.
Nothing is written to results/ or traces/.

    python scripts/m2_retrieval_report.py                      # dev, smoke, example sessions
    python scripts/m2_retrieval_report.py contrib/G06.jsonl    # any question files
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.graph import LegalAgent                     # noqa: E402
from agent.memory.m0_window import WindowMemory        # noqa: E402
from agent.memory.m2_facts import FactMemory           # noqa: E402
from harness.backends import make_backend              # noqa: E402
from harness.common import Corpus, load_config, norm_text, read_jsonl  # noqa: E402
from harness.retriever import BM25Retriever            # noqa: E402

CONFIGS = {"M0": lambda: WindowMemory(), "M2 hint off": lambda: FactMemory(hint=False),
           "M2 hint on": lambda: FactMemory(hint=True)}


def run(files: list[Path]) -> dict:
    cfg = load_config()
    corpus = Corpus()
    retriever = BM25Retriever(corpus, cfg)
    # stats[file][config][row] = [n, retrieved, in_prompt, mem_tokens]
    stats: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0])))
    for fp in files:
        sessions = read_jsonl(fp)
        for label, make_memory in CONFIGS.items():
            agent = LegalAgent(make_memory(), make_backend("mock", cfg=cfg), cfg=cfg, corpus=corpus, retriever=retriever)
            seen: dict = {}
            original = agent.generate

            def capture(state, _orig=original, _seen=seen):
                out = _orig(state)
                _seen["hits"], _seen["prompt"] = state["hits"], out["messages"][1]["content"]
                _seen["mem"] = state.get("mem_tokens", 0)
                return out
            agent.generate = capture
            agent.graph = agent._build()   # rebuild so the graph uses the capturing node

            for s in sessions:
                agent.reset(s["session_id"])
                for i, t in enumerate(s["turns"], 1):
                    agent.respond(s["session_id"], i, t["user"])
                    g = t.get("gold")
                    if not g:
                        continue
                    rows = [s["type"]] + (["memory-dependent"] if g.get("memory_dependent") else []) + ["all"]
                    gold = set(g.get("citations") or [])
                    hit = bool(gold & {h.doc_id for h in seen["hits"]}) if gold else None
                    quotes = [norm_text(e["quote"]) for e in g.get("evidence") or []]
                    prompt = norm_text(seen["prompt"])
                    in_prompt = all(q in prompt for q in quotes) if quotes else None
                    for row in rows:
                        st = stats[fp.name][label][row]
                        st[0] += 1
                        st[1] += bool(hit)
                        st[2] += bool(in_prompt)
                        st[3] += seen["mem"]
    return stats


def report(stats: dict) -> None:
    for fname, per_config in stats.items():
        rows = sorted({r for c in per_config.values() for r in c}, key=lambda r: (r == "all", r))
        print(f"\n### {fname}\n")
        print("| turns | n | " + " | ".join(f"{c}: retrieved / in prompt / mem tok" for c in CONFIGS) + " |")
        print("|---|---|" + "---|" * len(CONFIGS))
        for row in rows:
            n = per_config["M0"][row][0]
            cells = []
            for c in CONFIGS:
                k, ret, inp, mem = per_config[c][row]
                cells.append(f"{ret}/{k} / {inp}/{k} / {mem / max(k, 1):.0f}")
            print(f"| {row} | {n} | " + " | ".join(cells) + " |")
    print("\nT5 turns have no gold documents, so their 'retrieved' and 'in prompt' counts are always 0.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", help="question files (default: dev, smoke, example sessions)")
    a = p.parse_args(argv)
    files = [Path(f) for f in a.files] or [ROOT / "harness/data" / f for f in
                                             ("dev.jsonl", "smoke.jsonl", "example_sessions.jsonl")]
    report(run(files))


if __name__ == "__main__":
    main()
