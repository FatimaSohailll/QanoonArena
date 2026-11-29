"""Build a self-contained, offline dashboard from recorded monitoring data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import json
from datetime import datetime, timezone


def write_webpage(path, *, group, backend, split, cfg, versions, traces, scores):
    payload = dict(group=group, backend=backend, split=split,
                   model=cfg["model"]["base_model"], seeds=cfg["seeds"],
                   versions=list(versions), traces=traces, scores=scores,
                   generated_at=datetime.now(timezone.utc).isoformat())
    # Trace text is untrusted. Escape script terminators and render data only
    # with textContent in the page, including question/answer/document text.
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    for char, replacement in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
                              ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        data = data.replace(char, replacement)
    template = (ROOT / "agent" / "monitoring" / "dashboard.html").read_text(encoding="utf-8")
    path.write_text(template.replace("__MONITORING_DATA__", data), encoding="utf-8")
