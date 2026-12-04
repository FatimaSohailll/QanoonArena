# MODEL_CARD.md — Group G06, training type A2

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | https://huggingface.co/menaIsTrying/qanoonarena-A2-G6 |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT then DPO |
| Adapter weights SHA-256 (previously reported; weights absent from this checkout) | `0f5eea36a2f6b5fcc5e1921a601dd97bd266f23f4bd1db4464195c9cc49e29a6` |
| Evaluation manifest `adapter_hash` | Dev: `8746daa39eae` for five A2 runs, `ab4f80107637` for M0+A2 seed 13. Secret test: `0e91fb221c4f` (seed 13), `1420fd726f48` (seed 42), `00e3dc2c5c97` / `869fc4840cde` (seed 2026, M0+A2 / M2+A2). See provenance below |

## System and intended use

QanoonArena is a student research prototype for question answering over the supplied
Pakistani statutes and Sindh High Court judgments, not legal advice. The LangGraph
pipeline is `memory_read -> retrieve -> generate -> cite_check -> memory_write`.
Retrieval uses fixed BM25 with top-k 5. M0 retains the previous two turns; M2 extracts
typed facts from user messages with deterministic rules, handles corrections, and
adds relevant legal terms to retrieval. The prompt and memory budgets are 3,072 and
768 tokens respectively. The citation checker flags unsupported or nonexistent
citations without changing the answer. A0 uses the base model; A2 adds the SFT + DPO
adapter.

## Training data
| Item | Value |
| --- | --- |
| Source | Train split, prompts built in `notebooks/qanoonarena_a2_kaggle.ipynb` (gold evidence first, then BM25; earlier user turns in QUESTION; empty MEMORY); logged in [DEVIATIONS.md](DEVIATIONS.md) |
| Number of SFT examples | 1,851 turns (T1: 800, T2: 358, T3: 199, T4: 307, T5: 187) |
| Leakage check passed | Checked dev.jsonl, smoke.jsonl, protected_hashes.txt with official training exemptions |
| A2 only: number of preference pairs | 1,664 pairs (T1: 800, T2: 358, T3: 199, T4: 307) |
| A2 only: how the rejected answers were made | Alternating real unsupported citations (832) and nonexistent sections (832) on non-abstaining, non-T5 turns |

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | 2 |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Learning rate (SFT) | 0.0002 (paged_adamw_8bit, cosine scheduler, warmup 0.03) |
| DPO beta and learning rate (A2) | beta = 0.1, lr = 5e-05 |
| Max sequence length | 2048 |
| Seed | 13 |

## Cost
| Item | Value |
| --- | --- |
| GPU | Tesla T4 16 GB |
| Training time (wall clock) | SFT 7,711.31 s (~2.14 h) + DPO 15,567.34 s (~4.32 h) = 23,278.65 s (~6.47 h) |
| GPU-hours | 6.47 GPU-hours |

The training counts, leakage-check result, hardware, timing, and weights SHA-256 above
were recorded during the training run in `notebooks/qanoonarena_a2_kaggle.ipynb`,
which also defines the full training procedure and package pins. The released adapter
on Hugging Face (linked above) is the artifact used for every A2 evaluation run. The
A2 adapter is shared by M0+A2 and M2+A2, so its training cost is incurred once.

## Training curves

![SFT training loss](results/training/loss_sft.png)
![DPO training loss](results/training/loss_dpo.png)

## Results on the practice set (mean of 3 seeds)

Recomputed from the official G06 dev CSV files using
`python -m harness.summarize --group G06 --split dev`. All four versions have results
for seeds **13, 42, 2026**, with the **hf** backend: 12 runs, each covering the same
100 conversations (241 generated turns, of which 100 have gold labels and are scored).
Mock G00 runs and the separate G06M24 and G06NH memory ablations are excluded.

| Version | Score / 100 (95% CI) | Accuracy | Citation F1 | Abstain F1 | Memory recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0+A0 | 62.36 [55.08, 69.36] | 0.6533 | 0.5194 | 0.6163 | 0.3250 |
| M0+A2 | 57.14 [50.12, 64.13] | 0.5733 | 0.4708 | 0.6350 | 0.2083 |
| M2+A0 | 91.22 [86.52, 95.31] | 0.8633 | 0.9319 | 0.9744 | 0.8500 |
| M2+A2 | 91.09 [86.55, 94.94] | 0.8500 | 0.8916 | 1.0000 | 0.9000 |

Accuracy and F1/recall values are fractions on a 0–1 scale. Accuracy uses the harness's
keyword rule (or expected abstention); citation F1 averages per-turn F1 on eligible
turns. The score weights accuracy 35%, citation F1 20%, abstain F1 15%, memory recall
15%, and token efficiency 15%. The summarizer uses the three-seed mean M0+A0 token
count as the efficiency baseline and 1,000 paired conversation bootstrap resamples
for 95% confidence intervals. These are development-set measurements, not a legal
expert assessment or secret-test results.

| Effect on score | Bootstrap mean (points) | 95% CI |
| --- | ---: | ---: |
| Memory (M2), averaged over A0 and A2 | +31.48 | [+25.34, +37.61] |
| Training (A2), averaged over M0 and M2 | -2.59 | [-7.26, +2.15] |
| Memory × training interaction | +4.99 | [-2.50, +12.93] |

M2 provides the clearest gain. M2+A0 has the highest mean score; M2+A2 has higher
memory recall and perfect abstention F1 on this dev set, but slightly lower accuracy
and citation F1. The training and interaction intervals include zero, so these runs
do not establish an overall score improvement from A2.

### Inference cost and citation grounding

| Version | Tokens / scored turn | Latency p50 (ms) | Latency p95 (ms) | Turns with ungrounded citations |
| --- | ---: | ---: | ---: | ---: |
| M0+A0 | 1697.2 | 9740 | 22168 | 9.00% |
| M0+A2 | 1620.2 | 8588 | 29152 | 1.00% |
| M2+A0 | 1383.9 | 8063 | 21999 | 2.67% |
| M2+A2 | 1362.2 | 9381 | 34358 | 0.00% |

Values are means across the three saved run summaries; latency columns average
per-run percentiles rather than pooling observations. Tokens include input and
output. These costs cover scored turns only. Zero ungrounded citations means cited
IDs existed in the corpus and were in the allowed retrieval/memory IDs; it does not
prove that the cited text supports the answer.

### Evaluation provenance and limitations

All 12 dev manifests and all 12 secret-test manifests share config hash `f1c935f7080e`,
prompt hash `20043fdea53f`, and corpus hash `6e449a2a1669`. A2 manifest hashes differ:
on dev, M0+A2 seed 13 records `ab4f80107637` while the other five A2 runs record
`8746daa39eae`; on the secret test each seed was run on a separate Kaggle account and
records its own value (`0e91fb221c4f` for seed 13 and `1420fd726f48` for seed 42, shared
by M0+A2 and M2+A2; `00e3dc2c5c97` and `869fc4840cde` for seed 2026).
`harness.evaluate` hashes every file in the adapter directory, which is distinct from
hashing only `adapter_model.safetensors`, so a different set of non-weight files in a
copy of the folder changes the value. Without the original directories/weights, the
reason for each difference cannot be established; identical A2 weights across all runs
are therefore unverified. The tables report all saved runs without modifying or
excluding them. Runtime package pins are documented in [DEVIATIONS.md](DEVIATIONS.md).

### Secret-test runs

Predictions for the released secret questions are in `results/G06_*_test_s{13,42,2026}`:
all four versions × the three fixed seeds, **hf** backend, 371 conversations and 931
generated turns per run, written by the unchanged `harness.evaluate`. The secret file
has no gold answers, so the evaluator writes no CSV or summary for these runs and they
are not scored here; official scores come from the instructor's leaderboard. The trace
bundle `submission/G06_traces_test.jsonl.gz` covers the 8 runs of seeds 13 and 42 (7,448
turns, validated by `harness.trace_export`); the seed-2026 trace files were not
recovered from the evaluation session, so its predictions are submitted without traces.

Answers that were not valid JSON (`parse_ok = false`, error code E8), out of 931 turns:

| Version | Seed 13 | Seed 42 | Seed 2026 |
| --- | ---: | ---: | ---: |
| M0+A0 | 2 | 2 | 3 |
| M2+A0 | 2 | 1 | 1 |
| M0+A2 | 37 | 34 | 35 |
| M2+A2 | 25 | 22 | 22 |

The A2 adapter produces clearly more malformed replies than the base model on the
secret set (about 2–4% of turns versus under 0.5%).

The [static dev dashboard](dashboard/G06_hf_dev.html) is populated from `results/G06_*_dev_s*` with
`python -m agent.monitoring.dashboard --group G06 --split dev --source results`.
Its wrong-citation percentage uses the existing retrieved-source presence checker
and a per-citation denominator, distinct from the per-turn harness ungrounded
rate above. The dashboard covers dev only; secret-test runs have no gold answers to score.

## Known failure cases

Examples below are observed M2+A2 seed 13 failures, checked against
`harness/data/dev.jsonl`, `results/G06_M2+A2_dev_s13.pred.jsonl`, and its scored CSV.
Error codes follow `harness/FORMAT.md`; labels here are an analysis of these examples,
not existing annotations in the CSV's empty `failure_code` column.

| Session / turn | Code | Observed failure |
| --- | --- | --- |
| DEV-T1-0010 / 1 | E1: did not find the right document | For the provision defining hurt, retrieval missed gold `PPC-332`; the model answered with sections 337I, 337G, 397, 336B, and 337J. |
| DEV-T3-0049 / 4 | E5: cited a section that does not support the answer | For the remembered qatl-e-amd matter, the model selected `PPC-317` (succession) instead of gold `PPC-300`, although both were retrieved. |
| DEV-T4-0065 / 5 | E2: used an old version of the law | Asked for the latest amendment to CPC section 104, the model cited the 1981 revision rather than the gold 2016 amendment, while citing the correct section ID `CPC-104`. |

Judgment interpretation also remains unreliable: DEV-T2-0031 / turn 1 answered
“dismissed” where the gold outcome is “allowed”, despite citing the correct judgment
`SHC-150237`. Keyword scoring can also reject related wording: DEV-T2-0036 answered
“acquitted” while the gold requires “set aside”. Citation grounding alone cannot
detect these answer-content errors.
