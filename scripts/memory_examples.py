"""Run the three MEMORY.md example conversations with the real model and print, for every turn,
what M2 wrote, what it read back, the retrieval hint, the documents found and the bot's answer.

On Colab (GPU), from the repository root:
    !python scripts/memory_examples.py                                    # M2 + A0 (Qwen as downloaded)
    !python scripts/memory_examples.py --adapter-path adapters/a2         # M2 + A2 (with your adapter)
Quick local check without a GPU (answers are fake):
    python scripts/memory_examples.py --backend mock

Output: printed to the screen, and saved as Markdown next to the trace in traces/
(traces/memory_examples_<time>.md and .jsonl). Copy each example's final answer into MEMORY.md.
Nothing is written to results/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import build_agent                  # noqa: E402
from harness.common import read_jsonl          # noqa: E402
from harness.tracing import Tracer             # noqa: E402


def _session(path: str, session_id: str) -> dict:
    return next(s for s in read_jsonl(ROOT / path) if s["session_id"] == session_id)


def examples() -> list[dict]:
    ex1 = _session("harness/data/dev.jsonl", "DEV-T3-0043")
    ex3 = _session("harness/data/train.jsonl", "TRN-T3-1664")
    return [
        {"title": "Example 1: memory working normally (dev DEV-T3-0043)",
         "turns": [t["user"] for t in ex1["turns"]], "gold": ex1["turns"][-1]["gold"]["citations"]},
        {"title": "Example 2: the user corrects an earlier fact",
         "turns": ["Someone took my mobile phone from my shop on 3 March 2025.",
                   "Sorry, it was 5 March, not 3 March.",
                   "I know who did it. It was my neighbour.",
                   "I still have some messages from that time on my phone.",
                   "Based on what I told you, which section of the Pakistan Penal Code, 1860 applies, "
                   "and on what date did it happen?"],
         "gold": ["PPC-379"]},
        {"title": "Example 3: a case where our memory still fails (train TRN-T3-1664)",
         "turns": [t["user"] for t in ex3["turns"]], "gold": ex3["turns"][-1]["gold"]["citations"]},
    ]


def run(memory: str, backend: str | None, adapter_path: str | None, seed: int) -> str:
    run_id = f"memory_examples_{time.strftime('%Y%m%d-%H%M%S')}"
    tracer = Tracer(run_id, str(ROOT / "traces"))
    bot = build_agent(memory, backend, adapter_path, seed, tracer)
    mem = bot.memory
    captured: dict = {}
    real_read, real_write = mem.read, mem.write

    def read(*a, **k):
        captured["read"] = real_read(*a, **k)
        return captured["read"]

    def write(*a, **k):
        captured["write"] = real_write(*a, **k) or []
        return captured["write"]

    mem.read, mem.write = read, write   # only observes; the memory itself is unchanged

    config = f"{memory.upper()}+{'A0' if not adapter_path else 'adapter ' + adapter_path}"
    out = [f"# M2 example conversations ({config}, backend={bot.backend.name}, seed={seed})", "",
           f"Trace: traces/{run_id}.jsonl", ""]
    for ex in examples():
        sid = ex["title"].split(":")[0].replace(" ", "-").lower()
        bot.reset(sid)
        out += [f"## {ex['title']}", "", f"Gold citation: {', '.join(ex['gold'])}", ""]
        for i, user in enumerate(ex["turns"], 1):
            answer, info = bot.respond(sid, i, user, run_id=run_id, config=config)
            r = captured["read"]
            hint_reason = next((it.get("hint_reason") for it in reversed(r.items) if "hint_reason" in it), "")
            stored = [f"{w.get('action', 'stored')} {w['type']}: {w['value'][:80]}" for w in captured["write"]]
            found = info["retrieved"]
            out += [f"### Turn {i}", "", f"**User:** {user}", "",
                    f"**memory_read** ({info['mem_tokens']} tokens):", "", "```",
                    r.text or "(empty)", "```", "",
                    f"**retrieval hint:** `{r.retrieval_hint or '(none)'}`" + (f" ({hint_reason})" if hint_reason else ""),
                    "",
                    f"**retrieved:** {', '.join(found)} - gold found: {bool(set(ex['gold']) & set(found))}", "",
                    f"**memory_write:** {'; '.join(stored) or 'nothing'}", "",
                    f"**bot answer:** {answer.answer}", "",
                    f"**citations:** {', '.join(answer.citations) or '(none)'} - abstain: {answer.abstain}", ""]
        out.append("")
    text = "\n".join(out)
    md = ROOT / "traces" / f"{run_id}.md"
    md.write_text(text, encoding="utf-8")
    return text + f"\nSaved: {md.relative_to(ROOT)} (and the trace {run_id}.jsonl)\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--memory", default="M2", help="memory to use (default M2)")
    p.add_argument("--backend", default=None, help="hf (default, needs a GPU), openai, or mock")
    p.add_argument("--adapter-path", default=None, help="your trained adapter, for the M2+A2 version")
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)
    print(run(a.memory, a.backend, a.adapter_path, a.seed))


if __name__ == "__main__":
    main()
