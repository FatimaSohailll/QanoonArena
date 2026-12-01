# DEVIATIONS.md — Group G06

List every change from the fixed rules in `harness/config.yaml` or the harness code.
If you made no changes, write "None" below and submit this file anyway.
Unreported changes remove your results from the paper and cost the Step 5 marks.

| Date | What we changed | Why | Which results it affects |
| --- | --- | --- | --- |
| 2026-11-30 | Pinned evaluation runtime environment packages to training-time versions: `transformers==4.57.6`, `tokenizers==0.22.1`, `peft==0.18.0`, `accelerate==1.10.1`, `bitsandbytes==0.50.2` | Kaggle updated its base environment to `transformers` 5.x where `apply_chat_template(..., return_tensors='pt')` returns a `BatchEncoding` instead of a Tensor, causing an `AttributeError: batch_size = inputs_tensor.shape[0]` in `harness/backends.py` during `generate()`. Pinned back to the training-time package versions recorded in `reports/train_info.json`. | All evaluation runs (avoids fatal runtime crash on generation). |
