# DEVIATIONS.md — Group G06

List every change from the fixed rules in `harness/config.yaml` or the harness code.
If you made no changes, write "None" below and submit this file anyway.
Unreported changes remove your results from the paper and cost the Step 5 marks.

| Date | What we changed | Why | Which results it affects |
| --- | --- | --- | --- |
| 2026-11-30 | Pinned evaluation runtime environment packages to training-time versions: `transformers==4.57.6`, `tokenizers==0.22.1`, `peft==0.18.0`, `accelerate==1.10.1`, `bitsandbytes==0.50.2` | Kaggle updated its base environment to `transformers` 5.x where `apply_chat_template(..., return_tensors='pt')` returns a `BatchEncoding` instead of a Tensor, causing an `AttributeError: batch_size = inputs_tensor.shape[0]` in `harness/backends.py` during `generate()`. Pinned back to the package versions the A2 adapter was trained with (the `PINS` list in `notebooks/qanoonarena_a2_kaggle.ipynb`); the evaluation notebook `notebooks/evaluation-a3.ipynb` installs the same pins. No harness file was changed. | All evaluation runs (avoids fatal runtime crash on generation). |
| 2026-11-30 | Built the SFT/DPO training prompts in `notebooks/qanoonarena_a2_kaggle.ipynb` instead of with `python -m harness.build_sft_data`. Each prompt has the fixed system prompt, the gold evidence documents first and then the configured BM25 documents within the token budget, the earlier user turns as a plain transcript inside QUESTION, and an empty MEMORY field. `harness/config.yaml` training settings and the harness code are unchanged. | Puts the supporting document in every training prompt so SFT learns to cite it, and keeps one prompt format for both M0 and M2, since the run-time MEMORY text differs between them. | The A2 adapter, so all M0+A2 and M2+A2 results. Neither memory format was seen in training, which may explain part of the small training effect. |
