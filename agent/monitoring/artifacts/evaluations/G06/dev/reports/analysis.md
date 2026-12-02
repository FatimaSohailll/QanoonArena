# G06: dev evaluation

Completed runs: **12/12**, using the **hf** backend and seeds **13, 42, 2026**.
Fact memory produces the clearest improvement: M2+A0 has the highest mean score
(91.22), closely followed by M2+A2 (91.09). These runs do not establish an overall
score improvement from A2 training.

## Evidence and evaluation coverage

This report uses the official CSVs and manifests in [results](../../../../../../../results),
the [compressed dev traces](../../../../../../../submission/G06_traces_dev.jsonl.gz),
and the reviewed annotations in [ERRORS.csv](../../../../../../../ERRORS.csv).
It supersedes the previous report that incorrectly showed zero completed runs.
The HTML, Markdown, and PNG in root-level [dashboard/](../../../../../../../dashboard/)
have been regenerated directly from saved results with `--source results`.
Their wrong-citation percentage uses the
existing retrieved-source presence checker and a per-citation denominator, distinct
from the per-turn harness ungrounded rate below. The separate `costs.json` still
contains stale missing-run values and is not a source for this report.

Each run covers the same **100 conversations**, with **241 generated turns** and
**100 gold-labeled turns**. Across all 12 runs, this gives 2,892 generated turns and
1,200 scored observations. The archive contains 17,352 spans: a root `turn` span
and all five required child spans for every generated turn. Context turns without
gold labels contribute to conversations and traces, but not to scored metrics.

All versions use Qwen/Qwen3-4B-Instruct-2507 and fixed BM25 retrieval (top-k 5).
M0 uses a two-turn window; M2 uses structured facts extracted from user messages
and relevant retrieval hints. A0 is the base model; A2 adds QLoRA SFT followed by
DPO. Mock G00 runs and the separate G06M24 experiment are excluded from the main
comparison.

## Results and effects

Reproduce the main comparison from the repository root:

```bash
python -m harness.summarize --group G06 --split dev
```

| Version | Score / 100 (95% CI) | Accuracy | Citation F1 | Abstain F1 | Memory recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0+A0 | 62.36 [55.08, 69.36] | 0.6533 | 0.5194 | 0.6163 | 0.3250 |
| M0+A2 | 57.14 [50.12, 64.13] | 0.5733 | 0.4708 | 0.6350 | 0.2083 |
| M2+A0 | 91.22 [86.52, 95.31] | 0.8633 | 0.9319 | 0.9744 | 0.8500 |
| M2+A2 | 91.09 [86.55, 94.94] | 0.8500 | 0.8916 | 1.0000 | 0.9000 |

Values are means across three seeds; accuracy and F1/recall are fractions on a
0–1 scale. Dev accuracy uses the harness's keyword rules or expected abstention,
not an expert legal judgment. Citation F1 is the mean per-turn F1 on eligible turns.
The composite weights accuracy 35%, citation F1 20%, abstain F1 15%, memory recall
15%, and token efficiency 15%. The summarizer uses the mean M0+A0 token count
across seeds as its shared efficiency baseline. Score intervals use 1,000 paired
conversation bootstrap resamples; the three seeded executions are not treated as
300 independent conversations.

| Effect on score | Bootstrap mean (points) | 95% CI |
| --- | ---: | ---: |
| Memory (M2), averaged over A0 and A2 | +31.48 | [+25.34, +37.61] |
| Training (A2), averaged over M0 and M2 | -2.59 | [-7.26, +2.15] |
| Memory × training interaction | +4.99 | [-2.50, +12.93] |

M2 improves accuracy, citation F1, abstention F1, and memory recall with both model
settings. A2 alone reduces the mean score from 62.36 to 57.14. With M2, A2 raises
memory recall from 0.85 to 0.90 and abstention F1 to 1.00, while accuracy and citation
F1 decrease slightly. Its mean score is 0.14 points below M2+A0. The training and
interaction intervals include zero, so neither establishes a clear overall effect.
The adapter provenance difference described below also limits attribution to a
single fixed trained artifact.

## Inference cost and citation grounding

| Version | Tokens / scored turn | Mean latency (ms) | Mean run p50 (ms) | Mean run p95 (ms) | Turns with ungrounded citations |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0+A0 | 1697.2 | 10678 | 9740 | 22168 | 9.00% |
| M0+A2 | 1620.2 | 11121 | 8588 | 29152 | 1.00% |
| M2+A0 | 1383.9 | 9959 | 8063 | 21999 | 2.67% |
| M2+A2 | 1362.2 | 12227 | 9381 | 34358 | 0.00% |

Tokens include input and output. Token counts and mean latency are computed from
the 300 scored turns per version. The percentile columns average the three saved
per-run percentiles rather than pooling observations. The ungrounded rate is the
fraction of scored turns with at least one citation whose ID does not exist or was
outside the allowed retrieval/memory IDs; it is not the fraction of citations that
are wrong.

M2+A2 uses the fewest tokens, but has the highest mean and p95 response latency on
scored turns. Lower token usage therefore does not imply lower latency in these
runs. It also has zero ungrounded citations under the harness's ID-based check.
That check does not establish semantic support: a model can cite a retrieved
judgment and still misstate its outcome, as the E5 examples below show.

The existing [model card](../../../../../../../MODEL_CARD.md) reports Tesla T4
training taking 7,711.31 seconds for SFT and 15,567.34 seconds for DPO, totaling
6.47 GPU-hours. These are previously recorded claims: `reports/train_info.json`
and the training logs are absent from this checkout, so the hardware and timing
cannot be independently reverified here. M0+A2 and M2+A2 share the adapter's
training cost; it must not be counted twice. A0 requires no additional assignment
fine-tuning, excluding backbone pretraining. The inference table excludes training.

## Analysis of 60 labeled failures

[ERRORS.csv](../../../../../../../ERRORS.csv) contains **60 distinct failed turn
executions**: 15 per version, with five from each seed within each version. Every
row has a primary code, an optional secondary code, run and trace identifiers,
the observed and expected answers, and evidence from the actual pipeline spans.
Definitions follow [harness/FORMAT.md](../../../../../../../harness/FORMAT.md).

| Primary code | Count | Observed mechanism |
| --- | ---: | --- |
| E1: did not find the right document | 13 | Retrieval missed the gold provision, sometimes despite relevant context still being present in memory. |
| E2: used an old or not-yet-valid version of the law | 10 | An older amendment was reported as the latest change. |
| E3: forgot a fact from an earlier message | 18 | The user's initial issue or section was absent from the later two-turn memory window. |
| E4: used a wrong or outdated fact from memory | 0 | No primary labels assigned in this sample. |
| E5: unsupported or nonexistent citation | 12 | A cited document did not support the answer's legal issue, statute attribution, or claimed disposition. |
| E6: answered when it should have abstained | 3 | An answer about a different Act accompanied `abstain=false` for an absent requested provision. |
| E7: abstained when it could have answered | 0 | No primary labels assigned in this sample. |
| E8: answer in the wrong format | 4 | Raw generation contained incomplete JSON or a trailing comma. |
| **Total** | **60** | |

Secondary codes add E1 to 18 E3 rows and E2 to three E8 rows; they do not represent
additional failed turns. The sample was deliberately balanced across versions and
seeds, not randomly sampled. Some M2 questions recur across seeds, with separate
execution traces. These counts cannot estimate overall failure rates or establish
that E4/E7 never occur. Related wording alone, such as “acquitted” versus a gold
“set aside”, was not sufficient to select a substantive mistake.

### Representative trace evidence

The trace IDs below identify records in the compressed archive; full annotations
and expected answers are in the root CSV.

| Version / seed | Session / turn | Code | Evidence | Trace ID |
| --- | --- | --- | --- | --- |
| M0+A2 / 13 | DEV-T3-0043 / 5 | E3 + E1 | Turn 1 supplied the pawnee's right of retainer issue. Later `memory_read` contained filler turns without the issue; `retrieve` missed gold CA-173 and the answer selected fraud under section 17. | `2ea007a4e4bd4cf1b53847a09a789bec` |
| M2+A2 / 13 | DEV-T1-0010 / 1 | E1 | Retrieval returned related hurt provisions but omitted PPC-332; the answer listed those related sections instead of the gold definition. | `643b7dce958a488ea645eb6f6395543e` |
| M2+A2 / 13 | DEV-T4-0065 / 5 | E2 | The model retrieved CPC-104 but answered with the 1981 amendment history rather than the required 2016 amendment. | `3deb262997134cc4a8280171938595b9` |
| M2+A2 / 13 | DEV-T2-0031 / 1 | E5 | The cited SHC-150237 was retrieved, but the model answered “dismissed”; the operative paragraph allows the execution application. | `4b4ebd28b69f4be688d5c7725e6c4ffb` |
| M2+A0 / 13 | DEV-T5-0091 / 1 | E6 | For absent SRA-113, the answer acknowledged the absence but discussed CPC-113 and set `abstain=false`. This is an abstention-policy failure, not a claim that SRA-113 exists. | `ea34754534554b85adfdcf93d086420e` |
| M2+A2 / 2026 | DEV-T4-0069 / 4 | E8 + E2 | Raw JSON had a trailing comma in the citations array and `parse_ok=false`; the answer also used 1981 history instead of the required 2001 amendment. | `a554647949c64016a7c302663a90c24f` |

The failures suggest three separate improvements to investigate: retain the user's
legal issue across filler turns, improve retrieval of the precise provision, and
check answer content against the cited evidence. Output-format enforcement and
explicit amendment-date selection address additional failures. These are proposed
directions; the saved runs do not measure their effectiveness.

## Separate memory experiment: G06M24

The [evaluation notebook](../../../../../../../notebooks/evaluation-a3.ipynb)
defines a seed-13 experiment with `QA_M2_MAX_FACTS=24`, compared with the standard
12-fact setting. Saved G06M24 results exist for M0+A0 and M2+A0; they are separate
from the official 12-run matrix.

| Group / version | Seed | Score | Accuracy | Citation F1 | Memory recall | Tokens / scored turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G06 / M0+A0 | 13 | 63.19 | 0.6600 | 0.5250 | 0.3500 | 1694.9 |
| G06M24 / M0+A0 | 13 | 63.19 | 0.6600 | 0.5250 | 0.3500 | 1694.9 |
| G06 / M2+A0 | 13 | 90.97 | 0.8600 | 0.9250 | 0.8500 | 1383.0 |
| G06M24 / M2+A0 | 13 | 90.97 | 0.8600 | 0.9250 | 0.8500 | 1383.0 |

The saved M2+A0 quality metrics and token counts are unchanged. This single-seed
comparison provides no observed benefit from the intended capacity increase on
these conversations. It does not establish equivalence in general. The manifests
do not record `QA_M2_MAX_FACTS`, so the actual 24-fact runtime setting cannot be
independently confirmed from those files. The dev trace bundle above contains the
12 G06 runs, not the G06M24 runs. Scores here are individual saved-run values,
not three-seed means or additional confidence-interval estimates.

## Provenance and limits

- All 12 main manifests record the same config hash `f1c935f7080e`, prompt hash
  `20043fdea53f`, and corpus hash `6e449a2a1669`.
- M0+A2 seed 13 records adapter hash `ab4f80107637`; the other five A2 runs record
  `8746daa39eae`. The evaluator hashes the adapter directory, not just its weights.
  Without the original directories and weights, identical A2 artifacts across
  seeds cannot be verified, and the reason for the difference is unknown.
- Runtime package pins are documented in [DEVIATIONS.md](../../../../../../../DEVIATIONS.md).
  Matching manifest hashes do not record every package or memory environment setting.
- Dev scores depend on gold keywords, abstention flags, and citation IDs. They do
  not replace an assessment of legal correctness or citation entailment. The
  citation monitor flags IDs without repairing generated answers.
- No secret-test result files are present. All conclusions here concern the dev
  set; the chatbot remains a student research prototype, not legal advice.
