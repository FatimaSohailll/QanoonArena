"""Compare four versions on score, tokens, speed, and wrong citations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import argparse
import html
import json
import re
from datetime import datetime, timezone
from statistics import mean

from .citation_checker import wrong_citations
from .common import OUTPUT, VERSIONS, cli, config

COLORS = ("#2563eb", "#0d9488", "#d97706", "#9333ea")
TEMPLATE = Path(__file__).with_name("dashboard.html")

METRICS = (
    ("score", "Score", "out of 100", 2, ""),
    ("tokens", "Tokens", "input + output per turn", 1, ""),
    ("speed", "Speed", "seconds per turn", 2, " s"),
    ("wrong_citations", "Wrong citations", "% of citations absent from retrieved sources", 2, "%"),
)


def comparison(records, scores):
    summary = []
    for version in VERSIONS:
        rows = records[version]
        scored = [row["score"] for row in scores if row["version"] == version]
        has_citations = bool(rows) and all(row.get("cited_sections") is not None and
                                         row.get("retrieved_documents") is not None for row in rows)
        citations = sum(len(row["cited_sections"]) for row in rows) if has_citations else 0
        wrong = sum(len(wrong_citations(row["cited_sections"], row["retrieved_documents"]))
                    for row in rows) if has_citations else 0
        summary.append(dict(
            version=version, seeds=sorted({row["seed"] for row in rows}), n_turns=len(rows),
            score=mean(scored) if rows and scored else None,
            tokens=mean(row["prompt_tokens"] + row["completion_tokens"] for row in rows) if rows else None,
            speed=mean(row["latency_ms"] for row in rows) / 1000 if rows else None,
            wrong_citations=wrong / citations * 100 if citations else None,
        ))
    return summary


def write_webpage(path, *, group, backend, split, cfg, versions, traces, scores,
                  summary=None, note="", basis="successful recorded messages"):
    if summary is None:
        records = {version: [row for row in traces if row["version"] == version and row.get("status") == "ok"]
                   for version in versions}
        summary = comparison(records, scores)
    payload = dict(group=group, backend=backend, split=split, model=cfg["model"]["base_model"],
                   seeds=cfg["seeds"], versions=list(versions), summary=summary,
                   traces=traces, scores=scores, generated_at=datetime.now(timezone.utc).isoformat())
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    for char, replacement in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
                              ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        data = data.replace(char, replacement)

    def label(row):
        return html.escape(row["version"][:2] + "+" + row["version"][2:])

    def value(row, key, digits, suffix=""):
        return "Unavailable" if row[key] is None else f"{row[key]:,.{digits}f}{suffix}"

    charts = []
    for key, title, subtitle, digits, suffix in METRICS:
        maximum = 100 if key == "score" else max([row[key] or 0 for row in summary] + [1])
        bars = []
        for i, row in enumerate(summary):
            width = min(100, max(0, (row[key] or 0) / maximum * 100))
            text = value(row, key, digits, suffix)
            bars.append(
                f'<div class="bar-row"><span class="version-label">{label(row)}</span>'
                f'<div class="track" aria-hidden="true"><div class="bar" style="width:{width:.3f}%;'
                f'background:{COLORS[i % len(COLORS)]}"></div></div><strong>{text}</strong></div>'
            )
        charts.append(f'<section class="panel" aria-label="{title} comparison"><h2>{title}</h2>'
                      f'<p class="unit">{subtitle}</p><div class="bars">{"".join(bars)}</div></section>')
    table_rows = []
    for row in summary:
        seeds = ", ".join(map(str, row["seeds"])) or "none"
        coverage = html.escape(f"Seeds: {seeds} · {row['n_turns']} turns")
        cells = "".join(f"<td>{value(row, key, digits, suffix)}</td>"
                        for key, _, _, digits, suffix in METRICS)
        table_rows.append(f'<tr><th scope="row">{label(row)}<span class="coverage">{coverage}</span></th>{cells}</tr>')
    available_seeds = sorted({seed for row in summary for seed in row["seeds"]})
    subtitle = (f"{group} · {split} · {backend.upper()} · "
                f"{sum(len(row['seeds']) for row in summary)} runs · Seeds: "
                + (", ".join(map(str, available_seeds)) or "none"))
    template = TEMPLATE.read_text(encoding="utf-8")
    replacements = {
        "__PAGE_TITLE__": html.escape(f"QanoonArena · {group} / {split}"),
        "__SUBTITLE__": html.escape(subtitle),
        "__CHARTS__": "".join(charts),
        "__TABLE_ROWS__": "".join(table_rows),
        "__NOTES__": html.escape(note or f"Metrics summarize {basis}. Wrong citations check source presence, not semantic correctness."),
        "__MONITORING_DATA__": data,
    }
    # Replace template tokens in one pass so recorded data cannot introduce tokens.
    output = re.sub("|".join(map(re.escape, replacements)), lambda match: replacements[match[0]], template)
    path.write_text(output, encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("hf", "mock"), default="hf")
    p.add_argument("--split", choices=("smoke", "dev", "test"), default="smoke")
    p.add_argument("--source", choices=("auto", "monitoring", "formal", "results"), default="auto",
                   help="Default: formal for dev/test; monitoring for smoke. results reads saved runs directly.")
    p.add_argument("--group", required=True)
    args = p.parse_args(argv)
    if not args.group.isalnum():
        raise ValueError("--group must contain only letters and digits.")
    cfg = config()
    formal = args.source == "formal" or (args.source == "auto" and args.split != "smoke")
    saved = args.source == "results"
    if (formal or saved) and (args.backend != "hf" or args.split == "smoke"):
        raise ValueError("Formal/results dashboards require hf and the dev or test split.")
    records = {version: [] for version in VERSIONS}
    web_traces, web_scores = [], []
    if saved:
        from .result_data import load_results

        records, web_scores = load_results(ROOT, args.group, args.split, cfg)
    elif formal:
        from .evaluation_report import formal_data

        _, rows, web_scores = formal_data(args.group, args.split, cfg)
        for row in rows:
            web_traces.append(row)
            records[row["version"]].append(row)
    else:
        for path in sorted((OUTPUT / "traces" / args.backend / args.split).glob("*.jsonl")):
            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid trace JSON at {path.relative_to(ROOT)}:{number}") from exc
                    if row.get("version") not in records:
                        raise ValueError(f"Unknown trace version in {path.relative_to(ROOT)}:{number}")
                    web_traces.append(row)
                    if row.get("status") == "ok":
                        records[row["version"]].append(row)
        for path in sorted((OUTPUT / "scores" / args.backend / args.split).glob("*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("group") == args.group and row.get("version") in records:
                web_scores.append({key: row[key] for key in ("version", "seed", "score")})

    summary = comparison(records, web_scores)
    basis = "scored turns" if saved else "successful recorded messages"
    note = (f"Tokens include input + output; speed is mean seconds per turn ({basis}). "
            "Wrong citations = cited IDs absent from retrieved sources / all cited IDs; "
            "this checks source presence, not semantic correctness. Unavailable means missing data or no citations.")
    if saved:
        note += " Scores use the official harness with a shared M0+A0 token baseline; without that baseline scores are unavailable."
    lines = [f"# {args.group}: {args.split} comparison", "", f"Backend: {args.backend}. Source: {args.source}.", "",
             "| Version | Seeds | Score / 100 | Tokens / turn | Speed (s / turn) | Wrong citations (%) |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary:
        values = ["Unavailable" if row[key] is None else f"{row[key]:.{digits}f}"
                  for key, digits in (("score", 2), ("tokens", 1), ("speed", 2), ("wrong_citations", 2))]
        label = row["version"][:2] + "+" + row["version"][2:]
        lines.append(f"| {label} | {', '.join(map(str, row['seeds'])) or 'None'} | " + " | ".join(values) + " |")
    lines += ["", note]
    markdown = "\n".join(lines)
    print(markdown)
    out = ROOT / "dashboard" / f"{args.group}_{args.backend}_{args.split}"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_webpage(out.with_suffix(".html"), group=args.group, backend=args.backend, split=args.split,
                  cfg=cfg, versions=VERSIONS, traces=web_traces, scores=web_scores,
                  summary=summary, note=note, basis=basis)
    out.with_suffix(".md").write_text(markdown + "\n", encoding="utf-8")
    print(f"Saved webpage: {out.with_suffix('.html').relative_to(ROOT)}")
    plot(out.with_suffix(".png"), summary, args.group, args.split, basis)
    print(f"Saved chart: {out.with_suffix('.png').relative_to(ROOT)}")


def plot(path, summary, group, split, basis):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    fig.patch.set_facecolor("#f5f7fa")
    metrics = (("score", "Score / 100", 2),
               ("tokens", "Tokens / turn", 1),
               ("speed", "Speed (s / turn)", 2),
               ("wrong_citations", "Wrong citations (%)", 2))
    for ax, (key, title, digits) in zip(axes.flat, metrics):
        available = [(i, row[key]) for i, row in enumerate(summary) if row[key] is not None]
        xs = [value for _, value in available]
        ax.barh([i for i, _ in available], xs, color=[COLORS[i] for i, _ in available], height=.55)
        limit = 100 if key == "score" else max(max(xs, default=0) * 1.28, 1)
        ax.set_xlim(0, limit)
        for i, row in enumerate(summary):
            value = row[key]
            label = "Unavailable" if value is None else f"{value:.{digits}f}"
            ax.text((value or 0) + limit * .02, i, label, va="center", fontsize=10)
        ax.set_yticks(range(len(summary)), [row["version"][:2] + "+" + row["version"][2:] for row in summary])
        ax.set_ylim(len(summary) - .4, -.6)
        ax.set_title(title, loc="left", fontsize=12, pad=14)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="both", length=0)
    fig.suptitle(f"QanoonArena · {group} / {split}", fontsize=18, fontweight="bold", y=.98)
    fig.text(.5, .015, f"Tokens and speed: {basis}. Wrong citations: absent from retrieved sources; not a semantic check.",
             ha="center", fontsize=9, color="#526273")
    fig.tight_layout(rect=(0, .045, 1, .94), h_pad=3, w_pad=3)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(cli(main))
