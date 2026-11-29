"""Print a comparison table and save an interactive webpage and PNG chart."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import argparse
import json
from statistics import mean

from .citation_checker import wrong_citations
from .common import OUTPUT, VERSIONS, cli, config
from .webpage import write_webpage


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("hf", "mock"), default="hf")
    p.add_argument("--split", choices=("smoke", "dev", "test"), default="smoke")
    p.add_argument("--source", choices=("auto", "monitoring", "formal"), default="auto",
                   help="Default: formal for dev/test; monitoring for smoke")
    p.add_argument("--group", required=True, help="Select this group's saved scores")
    args = p.parse_args(argv)
    if not args.group.isalnum():
        raise ValueError("--group must contain only letters and digits.")
    cfg = config()
    formal = args.source == "formal" or (args.source == "auto" and args.split != "smoke")
    if formal and (args.backend != "hf" or args.split == "smoke"):
        raise ValueError("Formal dashboards require hf and the dev or test split.")
    records = {v: [] for v in VERSIONS}
    web_traces = []
    for path in ([] if formal else sorted((OUTPUT / "traces" / args.backend / args.split).glob("*.jsonl"))):
        with path.open(encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid trace JSON at {path.relative_to(ROOT)}:{number}") from exc
                if row.get("version") not in records:
                    raise ValueError(f"Unknown trace version in {path.relative_to(ROOT)}:{number}")
                web_row = dict(row)
                web_row["wrong_citations"] = wrong_citations(row["cited_sections"], row["retrieved_documents"])
                web_traces.append(web_row)
                if row.get("status") == "ok":
                    records[row["version"]].append(row)
    scores = {v: [] for v in VERSIONS}
    web_scores = []
    for path in ([] if formal else sorted((OUTPUT / "scores" / args.backend / args.split).glob("*.json"))):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("group") == args.group and row.get("version") in scores:
            scores[row["version"]].append(row["score"])
            web_scores.append({k: row[k] for k in ("version", "seed", "score")})
    if formal:
        from .evaluation_report import formal_data

        _, rows, web_scores = formal_data(args.group, args.split, cfg)
        for row in rows:
            web_row = dict(row)
            web_row["wrong_citations"] = wrong_citations(row["cited_sections"], row["retrieved_documents"])
            web_traces.append(web_row)
            records[row["version"]].append(row)
        for row in web_scores:
            scores[row["version"]].append(row["score"])
    values = {}
    lines = [f"Backend: {args.backend}; question set: {args.split}; group: {args.group}", "",
             "| Version | Score | Mean tokens/message | Mean latency (ms) | Wrong-citation rate |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for version in VERSIONS:
        rows = records[version]
        if not rows:
            values[version] = [None] * 4
            lines.append(f"| {version} | not run | not run | not run | not run |")
            continue
        citations = sum(len(r["cited_sections"]) for r in rows)
        wrong = sum(len(wrong_citations(r["cited_sections"], r["retrieved_documents"])) for r in rows)
        values[version] = [mean(scores[version]) if scores[version] else None,
                           mean(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
                           mean(r["latency_ms"] for r in rows), wrong / citations if citations else None]
        score, tokens, latency, rate = values[version]
        score_text = f"{score:.2f}" if score is not None else "not scored"
        rate_text = f"{rate:.2%}" if rate is not None else "n/a (no citations)"
        lines.append(f"| {version} | {score_text} | {tokens:.1f} | {latency:.1f} | {rate_text} |")
    markdown = "\n".join(lines)
    print(markdown)
    out = OUTPUT / "dashboard" / f"{args.group}_{args.backend}_{args.split}"
    if formal:
        from .evaluation import formal_dir

        out = formal_dir(args.group, args.split) / "reports" / f"{args.group}_hf_{args.split}"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_webpage(out.with_suffix(".html"), group=args.group, backend=args.backend, split=args.split,
                  cfg=cfg, versions=VERSIONS, traces=web_traces, scores=web_scores)
    out.with_suffix(".md").write_text(markdown + "\n", encoding="utf-8")
    print(f"Saved webpage: {out.with_suffix('.html').relative_to(ROOT)}")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ModuleNotFoundError("PNG chart requires matplotlib in the existing .venv; see monitoring/README.md.") from exc
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for column, (ax, title) in enumerate(zip(axes.flat, ("Score (0–100)", "Mean tokens/message",
                                                        "Mean latency (ms)", "Wrong-citation rate (%)"))):
        xs = [i for i, v in enumerate(VERSIONS) if values[v][column] is not None]
        ys = [values[VERSIONS[i]][column] * (100 if column == 3 else 1) for i in xs]
        ax.bar(xs, ys, color=["#2563eb", "#0d9488", "#d97706", "#9333ea"][:len(xs)])
        for i, v in enumerate(VERSIONS):
            if values[v][column] is None:
                label = "not run" if not records[v] else ("not scored" if column == 0 else "n/a")
                ax.text(i, .03, label, ha="center", transform=ax.get_xaxis_transform(), fontsize=8)
        ax.set_xticks(range(len(VERSIONS)), VERSIONS)
        ax.set_xlim(-.6, 3.6)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
    fig.suptitle(f"QanoonArena monitoring — {args.group}, {args.backend}, {args.split}")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=160)
    plt.close(fig)
    print(f"Saved chart: {out.with_suffix('.png').relative_to(ROOT)}")


if __name__ == "__main__":
    raise SystemExit(cli(main))
