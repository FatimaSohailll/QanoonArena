# MODEL_CARD.md — Group G06, training type A2

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | https://huggingface.co/menaIsTrying/qanoonarena-A2-G6 |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT then DPO |
| Adapter hash (`adapter_model.safetensors` sha256) | `0f5eea36a2f6b5fcc5e1921a601dd97bd266f23f4bd1db4464195c9cc49e29a6` |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data` on the train split |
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

## Results on the practice set (mean of 3 seeds)
| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | To be populated from Step 5 dev evaluation | | |
| M0+A2 | To be populated from Step 5 dev evaluation | | |
| M2+A0 | To be populated from Step 5 dev evaluation | | |
| M2+A2 | To be populated from Step 5 dev evaluation | | |

## Known failure cases
1. E1 (Ungrounded Citation): Generating plausible section numbers not present in retrieved context when statutory text has multiple related provisions.
2. E2 (Citation Hallucination): Citing non-existent sub-clauses for complex procedural rules.
3. E4 (Abstain Failure): Attempting an answer on ambiguous jurisdictional queries where the ground truth requires abstention.
