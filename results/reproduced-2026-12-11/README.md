# Reproduction run, 2026-12-11

Environment: Python 3.10.12, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.7.2.

| File | Produced by | Matches the reported table |
| --- | --- | --- |
| `results_exp1.csv` | `python exp1.py` | Yes, to three decimals (Table 11). PhiUSIIL is a fixed release, so this reproduces on any download. |
| `results_exp1_raw.csv` | `python exp1.py` | Per-seed rows behind the summary. |
| `results_exp2_livefeed.csv` | `python exp2.py` | No. The corpus was rebuilt from the PhishTank feed as it stood on 2026-12-11 (42,232 verified URLs against 42,236 at snapshot time), so the sampled 10,000 phishing URLs differ. In-domain rows match; transfer rows move. |
| `results_exp2b_livefeed.csv` | `python exp2b.py` | No, for the same reason. Reverse-transfer F1 98.64% against the reported 99.47%. |
| `table12_reproduced.csv` (in `results/`) | `python reproduce_table12.py` | Yes. Reads `data/corpus2.csv` and `data/corpus2_www.csv` and reproduces every row of Table 12 to two decimals. |

The reported transfer figures are tied to the frozen snapshots in `data/`.
`reproduce_table12.py` is the script that reproduces them.
