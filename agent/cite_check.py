"""Runtime citation monitor (Step 4, item 2).

The agent calls check() in the cite_check node, after generation and before memory_write.
`allowed_ids` holds every document id the bot saw this turn (retrieved + memory).

Policy: flag ungrounded citations without changing the answer or abstention.
This preserves generation errors for comparison across all four versions.
Reasoning and limitations: agent/monitoring/CITATION_POLICY.md.
The flags you return are written to the cite_check span of every trace.
"""
from __future__ import annotations


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {a.split("@")[0] for a in allowed_ids}
    ungrounded = [
        c for c in answer.citations
        if not corpus.exists(c)
        or (c not in allowed_ids and c.split("@")[0] not in allowed_base)
    ]
    flags = {
        "ungrounded": ungrounded,
        "n_ungrounded": len(ungrounded),
        "action": "flagged" if ungrounded else "none",
    }
    return answer, flags
