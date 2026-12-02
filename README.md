# QanoonArena

QanoonArena is a legal question-answering research project over Pakistani statutes
and Sindh High Court judgments. Group G06 compares structured fact memory (M2)
and an SFT + DPO adapter (A2) on the same
`Qwen/Qwen3-4B-Instruct-2507` backbone.

The LangGraph agent reads conversation memory, retrieves documents with BM25,
generates an answer, checks citation grounding, and writes memory. M2 extracts
facts from user messages, handles corrections, and supplies relevant retrieval
hints. The citation checker records grounding failures without rewriting answers.

This is a student research prototype, not legal advice.

## Results and dashboard

The dev evaluation covers four versions and seeds **13, 42, 2026**: 12 HF runs,
each with 100 conversations and 100 scored turns.

| Version | Memory | Model | Mean dev score / 100 |
| --- | --- | --- | ---: |
| M0+A0 | Two-turn window | Base model | 62.36 |
| M0+A2 | Two-turn window | SFT + DPO adapter | 57.14 |
| M2+A0 | Structured facts | Base model | 91.22 |
| M2+A2 | Structured facts | SFT + DPO adapter | 91.09 |

Open the static [dashboard](dashboard/G06_hf_dev.html),
[PNG chart](dashboard/G06_hf_dev.png), or
[comparison table](dashboard/G06_hf_dev.md) for score, tokens, speed, and wrong
citations. The HTML works offline.

- [Evaluation analysis](agent/monitoring/artifacts/evaluations/G06/dev/reports/analysis.md):
  confidence intervals, effects, costs, and failure examples.
- [Model card](MODEL_CARD.md): adapter, training details, results, and provenance limitations.
- [Memory design](MEMORY.md): fact extraction, correction handling, and retrieval policy.
- [Error annotations](ERRORS.csv): 60 labeled failed turn executions with trace IDs and evidence.
- [Compressed dev traces](submission/G06_traces_dev.jsonl.gz): all 12 runs and their pipeline spans.
- [Runtime deviations](DEVIATIONS.md): recorded environment pins.

Scores use the official harness. The dashboard's wrong-citation percentage checks
retrieved-source presence, not semantic correctness. See the analysis and model
card for metric definitions and the recorded adapter-hash difference.

Regenerate the dashboard from saved results without loading a model:

```bash
python -m agent.monitoring.dashboard --group G06 --split dev --source results
```

## Setup

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt \
  "transformers==4.57.6" "tokenizers==0.22.1" "peft==0.18.0" \
  "accelerate==1.10.1" "bitsandbytes==0.50.2" matplotlib
```

These are the recorded evaluation runtime pins. Model inference uses 4-bit loading
when CUDA is available. CPU inference is supported but slow.

The trained adapter is hosted at
[menaIsTrying/qanoonarena-A2-G6](https://huggingface.co/menaIsTrying/qanoonarena-A2-G6).
This checkout contains its configuration but not its weights.

## Run the agent

Start a conversation with M2 and the base model:

```bash
python scripts/chat.py --memory M2 --backend hf
```

Use the trained adapter:

```bash
python scripts/chat.py --memory M2 --backend hf \
  --adapter-path menaIsTrying/qanoonarena-A2-G6
```

Type `reset` to start a new conversation or `quit` to exit.

## Evaluation and training

Summarize the saved G06 dev results with confidence intervals:

```bash
python -m harness.summarize --group G06 --split dev
```

Run the full four-version evaluation with all three configured seeds. The
`G06RERUN` group label keeps new outputs separate from the saved G06 results:

```bash
bash scripts/run_all.sh G06RERUN M2 A2 menaIsTrying/qanoonarena-A2-G6
```

Evaluations write manifests, per-turn scores, and predictions to `results/`, and
pipeline spans to `traces/`. Configuration, prompts, retrieval, scoring, and
dataset formats are defined in [harness/config.yaml](harness/config.yaml) and
[harness/FORMAT.md](harness/FORMAT.md). No secret-test results are included.

The training workflow is in the
[Colab notebook](notebooks/finetune_qlora.ipynb) and
[Kaggle notebook](notebooks/qanoonarena_a2_kaggle.ipynb). The
[evaluation notebook](notebooks/evaluation-a3.ipynb) runs the comparison and the
separate memory-capacity experiment.

Run the model-free checks:

```bash
python -m unittest discover -s tests -q
```

## Repository layout

| Path | Contents |
| --- | --- |
| `agent/` | LangGraph agent, memory implementations, citation monitoring, and dashboard generator |
| `harness/` | Evaluation controls, corpus, datasets, scoring, and trace tools |
| `notebooks/` | Training and evaluation workflows |
| `results/` | Saved evaluations and training curves |
| `dashboard/` | Generated HTML, PNG, and Markdown comparisons |
| `submission/` | Compressed trace bundle |
| `contrib/` | G06 conversation dataset |
| `scripts/` | Chat, evaluation, and memory inspection commands |
| `tests/` | Model-free checks |
| `report/` | LaTeX results table |
