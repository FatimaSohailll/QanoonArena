# Runtime citation policy: flag only

The runtime monitor in `agent/cite_check.py` reports ungrounded citations and
returns the original answer object unchanged. The same policy applies to M0A0,
M2A0, M0A2, and M2A2.

## Decision rule

A citation is ungrounded if either:

1. The document does not exist in the harness corpus.
2. Its ID does not match any document in the turn's allowed IDs, using the
   harness's version-free matching convention where applicable.

The graph supplies allowed IDs from **retrieval plus memory**, so a valid
memory-provided source is not flagged merely because it was not retrieved again.
The checker returns `ungrounded`, `n_ungrounded`, and `action`. Action is
`"flagged"` when at least one citation is ungrounded, otherwise `"none"`.
It does not drop citations, rewrite claims, change abstention, or call a model.

## Reasoning

The assignment compares memory and adapter configurations. Keeping generated
answers intact preserves the errors we need to measure across all four versions.
Flagging makes unsupported source IDs visible without changing answer behavior
or masking citation failures in the evaluated output.

Removing a citation would leave the associated claim in the answer while hiding
the bad reference. Blocking the entire answer and forcing abstention would change
accuracy and abstention behavior, potentially introducing E7 failures on otherwise
answerable questions. We chose observation for this experiment rather than
post-generation correction. This is an experimental design decision; no real-model
comparison has established that it produces the highest composite score.

## Where the decision is recorded

The graph writes these fields into its `cite_check` trace span. The monitoring
wrapper also includes them under `cite_flags` in each new message JSONL record
and Langfuse metadata. Inspect these fields in the recorded JSONL traces; the
simplified dashboard shows only the aggregate four-version comparison.

The dashboard's wrong-citation rate remains a separate measurement: the pure
checker normalizes section references and checks their presence in retrieved
documents (or retrieved IDs for the saved-results source). Its scope excludes
memory-only sources, so its result can differ from the runtime flags. Both
measurements remain available in the dashboard and raw records respectively.

## Limits

An existing, allowed document ID does not prove that the document supports the
claim. Semantic support still needs review for E5 labeling. The runtime policy
also follows the harness's version-free grounding convention; it does not
establish whether a law was in force on the date in the question. E2 still needs
the harness's temporal evaluation and error review. An empty citation list is
not treated as an invalid ID; missing necessary citations remain an evaluation
or review issue. Flagging does not make an answer legally reliable.

The harness, memory implementations, and training code are unchanged. The owner
explicitly authorized editing `agent/cite_check.py` to activate this Step 4 policy.

## Model-free verification

```bash
.venv/bin/python -m unittest tests.test_cite_policy tests.test_citation_checker -v
```
