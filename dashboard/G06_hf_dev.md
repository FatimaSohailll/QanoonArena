# G06: dev comparison

Backend: hf. Source: results.

| Version | Seeds | Score / 100 | Tokens / turn | Speed (s / turn) | Wrong citations (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| M0+A0 | 13, 42, 2026 | 62.36 | 1697.2 | 10.68 | 16.23 |
| M2+A0 | 13, 42, 2026 | 91.22 | 1383.9 | 9.96 | 0.00 |
| M0+A2 | 13, 42, 2026 | 57.14 | 1620.2 | 11.12 | 3.17 |
| M2+A2 | 13, 42, 2026 | 91.09 | 1362.2 | 12.23 | 0.00 |

Tokens include input + output; speed is mean seconds per turn (scored turns). Wrong citations = cited IDs absent from retrieved sources / all cited IDs; this checks source presence, not semantic correctness. Unavailable means missing data or no citations. Scores use the official harness with a shared M0+A0 token baseline; without that baseline scores are unavailable.
