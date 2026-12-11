# Seeds and commands

Everything behind Tables 3 to 10 of *Measured Limits of URL-String Phishing Detection*, plus the two baseline scripts behind Table 11.

## Seeds

```
42  7  2026  13  101  555  1234  2024  3141  2718
```

The same seed drives both the split and the model's `random_state`, so a seed reproduces one complete run. Table 11's logistic-regression and shape-rule rows use the first three seeds (42, 7, 2026); everything else uses all ten.

## Protocol, as implemented

- Stratified 70/15/15: `train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)` then a 50/50 split of the remainder with the same seed. Every model in a run sees the same split.
- Phishing is the positive class. PhiUSIIL labels legitimate URLs 1 and phishing URLs 0, so precision, recall and F1 are computed with `pos_label=0`.
- The preliminary LightGBM is fitted on the training partition only; SHAP values come from `shap.TreeExplainer` on a random sample of 800 training URLs (`np.random.RandomState(seed)`); the top 20 features by mean absolute SHAP value are kept.
- Final LightGBM: `num_leaves=31, n_estimators=160, learning_rate=0.07`, threshold 0.5.

## Layout

```
PhiUSIIL_Phishing_URL_Dataset.csv   download from UCI, not included here
                                 the pipeline
results/                                 per-run results, one row per model per seed
X24.npy, y.npy                           built by run_10seeds.py on first run
results/pipeline/                                      created by the stages
```

Environment used for the published numbers: Python 3.10.12, LightGBM 4.7.0, SHAP 0.49.1, XGBoost 3.2.0, CatBoost 1.2.10, scikit-learn 1.7.2, pandas 2.3.3, NumPy 2.2.6, SciPy 1.15.3, matplotlib 3.10.9.

## Commands, one per table

Run everything from the repository root.

| Table | Command | Writes |
|---|---|---|
| 3 and 4 | `python run_10seeds.py` | `X24.npy`, `y.npy`, `shap_selection.csv`, `results_10seeds_raw.csv` (the SHAP-guided LightGBM row, with TP/FP/FN/TN) |
| 3 and 4 | `python rerun_all.py --stage models24` | `results/pipeline/models24.csv` (six families, ten seeds, with training and inference time) |
| 5 | `python rerun_all.py --stage models50` | `results/pipeline/models50.csv` (six families on the 50 numeric benchmark features, ten seeds) |
| 6 | `python rerun_all.py --stage ablation` | `results/pipeline/ablation.csv` (five feature sets, ten seeds) |
| 7 and 8 | `python rerun_all.py --stage ksweep` | `results/pipeline/ksweep.csv` (k in 4, 8, 12, 16, 20, 24; test and validation F1) |
| 9 | `python rerun_all.py --stage hparams` | `results/pipeline/hparams.csv` (27 configurations, ten seeds) |
| 10 | `python rerun_all.py --stage error` | `results/pipeline/errors.csv` and `results/pipeline/errors_seed<seed>.csv` (misclassified URLs by length, first split) |
| 4, and every statistic in the prose | `python stats_v5.py` | `results/pipeline/stats.json` (means, SDs, 95% CIs, paired Wilcoxon and Holm-corrected p-values) |
| Figures 2 to 5 | `python make_figs.py` | `results/pipeline/fig2_shap.png` to `results/pipeline/fig5_errors.png` |
| 11 (rule and logistic rows) | `python checks_shape_and_logreg.py` | `shape_rule_10seeds.csv`, `logreg26_3seeds.csv` |
| 12 | `python exp2.py` then `python exp2b.py` | `corpus2.csv`, `results_exp2.csv`, `results_exp2b.csv` |

A single stage can be run on chosen seeds with `--seeds 42,7`, which is how the pipeline was split across calls.

Table 12's scripts need `pt.csv` (the PhishTank verified-URLs export) and `top-1m.csv` (the Tranco list) in the working directory, both public downloads. The corpus those scripts build from them is included as `data/corpus2.csv` so the exact 20,000 URLs can be checked without downloading either source.

## Runtimes

Measured on one virtual core, Intel Xeon 6975P-C, 2.1 GB RAM:

| Stage | One seed | Ten seeds |
|---|---|---|
| `models24` | 20 s | about 3.5 minutes |
| `ksweep` | 18 s | about 3 minutes |
| `stats_v5.py` | 1 s | 1 s |
| `checks_shape_and_logreg.py` | 6 s for all ten seeds | 6 s |

The remaining stages were not timed separately here; they run 5 to 27 model fits per seed, so the same order of magnitude. `run_10seeds.py` spends about three minutes extracting the 24 features from 235,795 URLs on its first run and caches them in `X24.npy`, which every other stage reuses.

## Two things a reader should know

- **The 24 features are a reconstruction.** The manuscript lists them in Appendix A, Table A1; they are computed from the URL string alone by `features24.py`. The paper says so where the set is introduced.
- **Timings vary.** `train_s` and `infer_ms` in `results/pipeline/models24.csv` are wall-clock measurements from the run that produced the paper and will not repeat exactly; every accuracy, precision, recall and F1 value is deterministic given the seed and does.

## Difference from the scripts that produced the numbers

Only the path constants: `/downloads/repro` became `.` and the dataset path became `data/PhiUSIIL_Phishing_URL_Dataset.csv`, so the set runs from a clone with no editing. No logic, parameter, seed or split call was changed. Checked after the change: `models24` and `ksweep` for seed 42 reproduce the shipped rows exactly (all six models, all six k values), `stats_v5.py` reproduces `results/pipeline/stats.json` value for value (194 values), and `checks_shape_and_logreg.py` reproduces both baseline files exactly.
