# Step 4 monitoring

## Formal evaluation notebook: start here for Step 5

Upload [evaluate_kaggle.ipynb](../../notebooks/evaluate_kaggle.ipynb) to Kaggle and run it after
training has released the GPU. It runs **M0A0, M2A0, M0A2, M2A2 × the three
harness seeds**, saves traces from the same answers that are evaluated, produces
analysis and a webpage, and packages the original evaluator files unchanged.

Set the notebook's `ROOT`, `REPOSITORY_INPUT` if needed, `TRAINING_OUTPUT`, and
`GROUP`. `TRAINING_OUTPUT` is the folder containing the completed training
notebook's `adapters/sft_dpo`, `reports/train_info.json`, and
`reports/dpo_complete.json`. The intermediate `adapters/sft` is not A2.
Add the three Langfuse Secrets described below. The notebook permits downloading
the configured backbone **on Kaggle only**; no model is downloaded locally by
these implementation/validation steps. Set its download flag false to require
an existing cache instead.

Use `SPLIT="dev"` for full practice evaluations. Later reuse the same notebook
with `SPLIT="test"` and the actual released `SECRET_QUESTIONS` file. Question
filenames and all fixed controls come from the harness. The same trained A2
adapter is reused across the three evaluation seeds; no retraining is performed.

The notebook runs each version/seed in a fresh subprocess, always using `hf`.
M0A0 runs first to establish efficiency baselines. Missing A2 files print SKIP
and leave the matrix incomplete. Model/inference failures stop visibly.

### Outputs and resume

Formal evaluation calls the unchanged `harness.evaluate.run()`. Its configured
`results/` and `traces/` destinations, config hashes, scoring, and file formats
are retained. Unlike the smoke regression wrapper described later, formal
evaluation does **not** redirect these paths into monitoring artifacts.

Additional message JSONL, completeness receipts, archives, analysis, and the
dashboard live under `artifacts/evaluations/<group>/<dev-or-test>/`.
Both standard spans and monitoring records contain the evaluator's `run_id`;
their individual trace IDs remain separate. Every completed message is checked
against the original predictions for identical answers, retrieval IDs, tokens,
and latency. Monitoring data is sent to Langfuse when configured and always
retained locally.

By default, completed runs are reused only when input/source fingerprints,
baseline dependency, artifact hashes, and message/span coverage match. Incomplete
or outdated runs restart from their first conversation; their old artifacts are
moved unchanged under `artifacts/archive/`. `FORCE_RERUN=True` explicitly reruns
completed runs too. A new baseline invalidates dependent runs for the same seed.
Receipts are written only after completeness checks succeed. Check for **12/12**.

The notebook exports a ZIP preserving repository-relative `results/`, `traces/`,
`submission/`, and formal monitoring/report paths. It calls the harness trace
export checker before packaging. Practice/test ZIPs can be extracted into the
same final results folder. For another Kaggle session, attach the ZIP and set
`RESUME_ARCHIVE` before running. A separate recovery cell saves partial progress
without calling it a completed submission. Model caches/adapters are not bundled.

### Analysis and command-line equivalents

The notebook uses `harness.summarize` for scores, memory/training effects,
interaction, and 95% bootstrap intervals, and plots the values it prints.
Analysis uses only the selected complete matrix; partial/stale smoke traces are
excluded. Tokens and latency use the actual evaluated messages. Training GPU
hours use the recorded single-GPU retained SFT + DPO duration, verified against
the evaluated adapter's completion hashes. Missing/inconsistent timing is
unavailable, not zero. Both A2 versions share one training cost; do not add it
twice. Work lost after training checkpoints remains unmeasured.

If secret questions contain no gold answers, predictions and traces still save,
but scores and confidence intervals are marked pending. No scoring labels,
GPU timings, or numeric conclusions are invented. The separate memory-change
experiment is outside this notebook and no memory/training code is modified.

For individual formal runs from the repo root (requires an existing runtime/model):

```bash
python -m agent.monitoring.evaluation run --group G06 --split dev --version M0A0 --seed 13
python -m agent.monitoring.evaluation run --group G06 --split dev --version M2A2 --seed 13 --adapter-path adapters/sft_dpo
python -m agent.monitoring.evaluation status --group G06 --split dev
python -m agent.monitoring.evaluation report --group G06 --split dev --training-info reports/train_info.json
python -m agent.monitoring.evaluation package --group G06 --split dev
```

Example seeds must still appear in the config. The notebook reads and runs all
configured seeds automatically. Add `--force` to a single `run` to archive and
rerun its existing artifacts. Test runs require `--split test --questions <file>`.
Packaging rejects incomplete matrices, but reports can show partial progress.

Model-free integration checks (temporary fixture answers, not real experiment scores):

```bash
.venv/bin/python -m unittest tests.test_evaluation tests.test_cite_policy tests.test_citation_checker -v
```

## Development checks and standalone monitoring

For copy-paste Kaggle notebook cells, Langfuse Secrets setup, trace downloads,
and standalone smoke checks, see [KAGGLE_README.md](KAGGLE_README.md).

All commands run from the repository root using the existing `.venv`.
On Kaggle, run the same `python -m ...` commands with the notebook's Python
after installing the repository requirements. Each Python file has one `ROOT`
variable derived from its location; there are no machine-specific paths.

The development scripts' temporary question-set default is **smoke**, the harness's 30 conversations
(71 messages). Pass `--split dev` for the 100-conversation practice set later.
Question filenames are resolved using `harness.evaluate.SPLIT_FILES` and the
configured data directory. Model, corpus, retrieval, decoding, context limits,
scoring weights, regression tolerance, and allowed seeds come from the harness.
Missing/unclear required configuration stops the run. The default seed is the
first configured seed; other seeds must appear in that configuration.

## Dependencies and credentials

The repository runtime requirements must already be installed. Additional packages:

```bash
.venv/bin/python -m pip install 'langfuse>=4,<6' matplotlib
```

Langfuse is optional for local tracing. Configure these environment variables, or
create Kaggle Secrets with the same names and grant the notebook access:

- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- `LANGFUSE_BASE_URL` (your project's regional/self-hosted URL; otherwise SDK default)

Environment variables take precedence over Kaggle Secrets. No key is embedded in
source or trace records. Missing/incomplete credentials or an unavailable SDK use
local JSONL. Export failures leave local records intact; asynchronous SDK export
errors may also be reported by the SDK. Configure the URL for your own region.
See the [official Langfuse SDK documentation](https://langfuse.com/docs/observability/sdk/overview).

Local records are always retained for the dashboard, even with Langfuse enabled.
No environment variables are required for local tracing or unit tests. HF model
downloads require network access unless cached; the harness selects CPU or CUDA.
LangGraph must be installed: these scripts refuse the harness's sequential fallback.

## 1. Trace the chatbot

```bash
.venv/bin/python -m agent.monitoring.tracer --version M0A0 --seed 13 --limit-messages 2
.venv/bin/python -m agent.monitoring.tracer --version M2A0 --seed 13 --limit-messages 2
.venv/bin/python -m agent.monitoring.tracer --version M0A2 --seed 13 --adapter-path adapters/a2 --limit-messages 2
.venv/bin/python -m agent.monitoring.tracer --version M2A2 --seed 13 --adapter-path adapters/a2 --limit-messages 2
```

The example seed must still be present in your harness config. Omit it to select
the first configured seed. Omit `--limit-messages` to run all messages. It counts
messages, not conversations, and may stop partway through a conversation.
Memory resets between conversations and persists across their messages.

`--adapter-path` defaults to empty for A0. For A2, supply a repo-relative PEFT
directory containing `adapter_config.json` and `adapter_model.safetensors` or
`adapter_model.bin`. Until these exist, A2 commands print **SKIP** and exit cleanly
without loading the backbone. Remote adapter IDs are not supported by this check;
download an adapter directory first. No memory/training files are changed.

The wrapper captures the existing graph's returned state. Each message appends one
record to `artifacts/traces/<backend>/<split>/<version>_s<seed>.jsonl`, including:
trace ID, version, seed, question ID (`session_id:turn`), T1–T5 type, full memory-read
output, retrieved document IDs and chunk text, final answer, cited sections,
prompt/completion tokens, and elapsed milliseconds. A message failure writes an
error record with unavailable fields set to null, then fails visibly. Model-load
failure happens before a message starts and creates no message trace.

To use the wrapper in another caller, construct `MessageTracer`, then wrap a
`build_agent(...)` result in `MonitoredAgent`. Supply `question_types` mapping
session IDs to T1–T5, or pass `question_type=` on every `respond(...)` call.
Use `reset(session_id)` at conversation boundaries and `writer.close()` in finally.
The adapter is loaded by `build_agent` before wrapping, as in this CLI.

## 2. Check citations without a model

The runtime policy is **flag only**: record ungrounded citations and return the
answer unchanged. The decision rule, reasoning, and limitations are recorded in
[CITATION_POLICY.md](CITATION_POLICY.md). New message traces include its
`cite_flags`, also available in Langfuse metadata and the webpage trace inspector.

```bash
.venv/bin/python -m unittest tests.test_citation_checker -v
```

`wrong_citations(cited_sections, retrieved_documents)` returns original citations
absent from the documents. It accepts strings, dicts, or harness document/hit
objects. It handles section spelling, act names, document/case IDs, subsection
and suffix distinctions, and explicit version dates. Bare section references
can match any act; explicit acts must match. This checks presence, not whether
a document legally supports the answer. It observes answers without altering
the existing runtime citation policy or the harness score.

## 3. Run regression

```bash
.venv/bin/python -m agent.monitoring.regression --group G06 --version M0A0 --seed 13
.venv/bin/python -m agent.monitoring.regression --group G06 --version M2A0 --seed 13
.venv/bin/python -m agent.monitoring.regression --group G06 --version M0A2 --seed 13 --adapter-path adapters/a2
.venv/bin/python -m agent.monitoring.regression --group G06 --version M2A2 --seed 13 --adapter-path adapters/a2
```

Replace G06 if needed. This calls the unchanged `harness.evaluate.run`, including
its `score_turn` and `aggregate` scoring. Only the output destinations and builder
are scoped in-process to capture monitoring records. It runs all 30 smoke
conversations and verifies that count; there is no regression limit flag.
Run M0A0 first for each seed so the evaluator has its token-efficiency baseline.
If absent, the evaluator uses its own unchanged fallback for efficiency.

Results live under `artifacts/harness_results/<backend>/`; original harness spans
under `artifacts/harness_spans/<backend>/`. Scores live under
`artifacts/scores/<backend>/<split>/<group>_<version>_s<seed>.json`.
Runs compare against the last saved score for that group/version/seed/backend/split
when the harness config matches, print a warning for drops exceeding the configured
2-point tolerance, then save the new score. The previous score and run ID remain
in the saved record. A warning exits successfully, as requested; actual failures
exit nonzero without updating the reference. Missing adapters exit as **SKIP**.

## 4. Dashboard

```bash
.venv/bin/python -m agent.monitoring.dashboard --group G06
```

For formal results use `--split dev` or `--split test`; these select only validated
formal evaluations by default. To inspect standalone tracer/regression files on
the dev split instead, explicitly pass `--source monitoring --split dev`.
Smoke continues to select the standalone monitoring data. Formal dashboards save
under the corresponding evaluation `reports/` directory rather than the smoke
dashboard folder.

Open `agent/monitoring/artifacts/dashboard/G06_hf_smoke.html` in a browser
after running that command. The webpage is self-contained and works offline,
including when opened directly as a file: no server, CDN, API key, model load,
or additional frontend dependencies are needed. On Kaggle, download the generated
HTML from the notebook output and open it in your browser.

The webpage includes a four-version comparison, interactive metric chart,
configured-seed and question-type filters, CSV comparison export, and searchable
message traces. Select a question ID to inspect the answer, full memory-read
output, cited sections, unsupported citations, and retrieved document text.
Failed messages remain visible and are excluded from metric averages. Search and
the version selector filter the trace list; seed/type selectors also filter the
usage and citation metrics. Scores still represent full regression runs rather
than selected question types. Missing versions show **Not run**.

This is a snapshot of existing files, not a live connection to Langfuse. Rerun the
command and reopen or refresh the HTML after recording new traces or scores.
The generation time appears at the top of the page. Trace text is embedded as
escaped JSON and rendered as text, rather than executable HTML.

The same command also prints Markdown and saves `.md` and `.png` alongside the
`.html` under `artifacts/dashboard/`.
Scores average the latest saved score per seed for the selected group. Tokens and
latency average all successful message traces for the selected backend/split,
including repeated runs and limited verification runs. Trace metrics are shared
across groups; use one group per checkout. Wrong-citation rate is unsupported
citation count divided by total citation count, recomputed with the pure checker
against recorded retrieval chunks. No citations means `n/a`; no successful traces
means **not run**; traces without a regression score mean **not scored**. Errors
are retained in JSONL but excluded from averages. Missing versions have no bars.

`--backend mock` is available on tracer/regression/dashboard solely for explicit
pipeline development. Mock records and scores are isolated from real HF results;
they are invalid for submission. No command silently switches to mock.

## 5. Label errors

Fill `ERRORS.csv` using trace IDs from JSONL and the exact descriptions in
`ERROR_CODES.md`. Its requested six-column format differs from the harness's
submission CSV template; convert separately if the instructor requires that format.
No failures or labels are fabricated.

All output remains inside this monitoring directory. Local JSONL includes complete
memory and retrieved text; keep artifacts appropriate to your project data policy.
