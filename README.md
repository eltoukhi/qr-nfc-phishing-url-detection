# SHAP-guided LightGBM for phishing URL detection in QR code and NFC applications

Code and results for the manuscript:

> **An Explainable SHAP-Guided LightGBM Framework for Phishing URL Detection in QR Code and NFC Applications**  
> Ahmed E. Eltoukhy, Computer Science Department, Higher Institute of Management and Information Technology, Kafr Elsheikh, Egypt  
> Moustafa R. Kaseb, Computer Science Department, Faculty of Computers and Artificial Intelligence, Fayoum University, Fayoum, Egypt  
> Submitted, 2026.

QR codes and NFC tags deliver a URL that the user cannot inspect before opening it, so screening has to work on the URL string alone. This repository holds a reference implementation of the method described in the paper, together with the benchmark analysis reported in Sections 4.6 to 4.8.

## Contents

| Path | What it is |
| --- | --- |
| `pipeline/` | Protocol notes for the screening pipeline of Section 3 (the scripts themselves sit at the repository root). |
| `features.py` | Feature extractor used by the benchmark analysis: 26 generic URL-string features, plus the `https://www.<domain>/` shape rule. |
| `exp1.py` | Experiment 1: separability of PhiUSIIL against two rule baselines, logistic regression and gradient boosting on the 26 generic features. Three seeds. |
| `exp2.py` | Experiment 2: transfer between PhiUSIIL and a PhishTank/Tranco corpus, negatives written as `https://<domain>`. |
| `exp2b.py` | Experiment 2, second variant: negatives written as `https://www.<domain>/`. |
| `reproduce_table12.py` | Rebuilds the transfer table from the frozen URL snapshots in `data/`. |
| `features24.py` | The 24 URL-string features of Appendix A, computed from the URL string alone. |
| `run_10seeds.py` | SHAP-guided LightGBM over the ten seeds; writes the per-seed rows behind Tables 3 and 4 and the per-seed SHAP ranking. |
| `rerun_all.py` | The six stages behind Tables 5 to 10, one stage per call. |
| `stats_v5.py` | Means, standard deviations, confidence intervals and the paired Wilcoxon and Holm statistics, into `results/pipeline/stats.json`. |
| `make_figs.py` | Figures 2 to 5 from the result files. |
| `checks_shape_and_logreg.py` | The shape rule over ten seeds and the logistic regression over three, behind Table 11. |
| `SEEDS_AND_COMMANDS.md` | Seeds, protocol as implemented, one command per table, runtimes, environment. |
| `get_data.py` | Downloads the three public inputs into the repository root. |
| `results/` | Result files, including the reproduction run of 2026-12-11. |

## Method as implemented

**Screening pipeline** (Section 3; protocol in `pipeline/README.md`)

- 24 features computed from the URL string only: lengths, character counts, host and path structure, HTTPS scheme, IPv4 host, `www` prefix. No page content, no external lookup, no similarity index.
- SHAP-guided selection: mean absolute SHAP value computed on a random sample of 800 training URLs, top 20 features retained.
- LightGBM classifier with fixed hyperparameters: 31 leaves, 160 trees, learning rate 0.07.
- Stratified 70/15/15 split, repeated over ten random seeds; accuracy, precision, recall and F1 reported as mean ± standard deviation.

**Benchmark analysis** (`exp1.py`, `exp2.py`, `exp2b.py`)

- Experiment 1 uses 26 generic URL-string features and no SHAP. Splits are stratified 70/15/15 with seeds 42, 7 and 2026; the test partition holds 35,370 URLs.
- Rule A labels a URL legitimate if and only if it matches `^https://www\.[^/]+/?$`.
- Rule B adds a length threshold fitted on the validation partition only (T = 18 characters at every seed).
- Models C and D are logistic regression and histogram gradient boosting on the same 26 features.
- Experiment 2 builds a second corpus from 10,000 verified PhishTank phishing URLs and 10,000 Tranco top domains, then trains on one corpus and tests on the other in both directions. Seed 42.

## Data

| Input | Source | Snapshot used |
| --- | --- | --- |
| PhiUSIIL Phishing URL Dataset, 235,795 URLs (134,850 legitimate, 100,945 phishing), 56 columns | UCI Machine Learning Repository, dataset id 967 | Fixed release (file dated 2024-03-04) |
| PhishTank verified-online feed | https://data.phishtank.com/data/online-valid.csv | Rolling feed, 2026-12-11, 42,236 verified URLs |
| Tranco top-1M domain ranking | https://tranco-list.eu/top-1m.csv.zip | List ID 8PNVV |

`python get_data.py` downloads PhiUSIIL, PhishTank and Tranco into the repository root. `data/corpus2.csv` and `data/corpus2_www.csv` hold the two frozen 20,000-URL corpora used for the transfer table, so the reported numbers do not depend on the state of the live feeds. See `data/README.md` for counts, checksums and provenance.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python get_data.py            # PhiUSIIL, PhishTank, Tranco -> repository root

python exp1.py                # Table 11 (separability), ~25 s
python reproduce_table12.py   # Table 12 (transfer) from the frozen snapshots, ~20 s

python exp2.py                # rebuilds corpus 2 from the live feed, then transfer
python exp2b.py               # same with www-formatted negatives
```

`exp1.py` writes `results_exp1.csv` and `results_exp1_raw.csv`; `reproduce_table12.py` writes `results/table12_reproduced.csv`.

The screening pipeline needs its own environment and runs the ten seeds:

```bash
pip install -r requirements-pipeline.txt
python run_10seeds.py                  # Tables 3 and 4: SHAP selection and per-seed rows
python rerun_all.py --stage models24   # Tables 3 and 4: six model families
python rerun_all.py --stage models50   # Table 5
python rerun_all.py --stage ablation   # Table 6
python rerun_all.py --stage ksweep     # Tables 7 and 8
python rerun_all.py --stage hparams    # Table 9
python rerun_all.py --stage error      # Table 10
python stats_v5.py                     # every derived statistic
python make_figs.py                    # Figures 2 to 5
python checks_shape_and_logreg.py      # Table 11, rule and logistic rows
```

Every stage writes into `results/pipeline/`. `run_10seeds.py` caches the feature matrix in `X24.npy` on its first run, which takes about three minutes for 235,795 URLs, and the later stages reuse it. A single stage can be run on chosen seeds with `--seeds 42,7`.

## Results

Percentages throughout. The two sections are separate: the benchmark analysis is produced by the scripts in this repository and its outputs are in `results/`; the screening-pipeline figures are the values reported in the paper.

### Benchmark analysis (Sections 4.6 to 4.8)

Table 11, separability of PhiUSIIL (mean ± SD over seeds 42, 7 and 2026):

| Model | Features | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Rule: `https://www.<domain>/` shape | 1 rule | 99.59 ± 0.03 | 99.29 | 100.00 | 99.65 ± 0.03 |
| Rule plus URL length ≤ 18 | 2 rules | 98.94 ± 0.08 | 98.18 | 100.00 | 99.08 ± 0.07 |
| Logistic regression, generic | 26 | 99.75 ± 0.04 | 99.59 | 99.99 | 99.79 ± 0.03 |
| Gradient boosting, generic | 26 | 99.80 ± 0.03 | 99.67 | 99.99 | 99.83 ± 0.03 |

Table 12, cross-dataset transfer (seed 42, frozen snapshots):

| Setting | Test URLs | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| PhiUSIIL, logistic regression | 35,370 | 99.74 | 99.56 | 99.99 | 99.77 |
| PhiUSIIL, gradient boosting | 35,370 | 99.78 | 99.63 | 99.99 | 99.81 |
| PhiUSIIL to PhishTank/Tranco, logistic regression | 20,000 | 50.02 | 70.00 | 0.07 | 0.14 |
| PhiUSIIL to PhishTank/Tranco, gradient boosting | 20,000 | 50.02 | 70.00 | 0.07 | 0.14 |
| PhishTank/Tranco to PhiUSIIL, logistic regression | 35,370 | 49.34 | 97.30 | 11.75 | 20.96 |
| PhishTank/Tranco to PhiUSIIL, gradient boosting | 35,370 | 72.83 | 99.07 | 52.99 | 69.04 |
| PhishTank/Tranco, logistic regression, in-domain | 6,000 | 99.48 | 99.17 | 99.80 | 99.48 |
| PhiUSIIL to PhishTank/Tranco, www variant | 20,000 | 49.98 | 0.00 | 0.00 | 0.00 |
| PhishTank/Tranco (www) to PhiUSIIL, logistic regression | 35,370 | 99.39 | 98.95 | 100.00 | 99.47 |

### Screening pipeline (Section 4.1)

Table 3, the screening pipeline over ten seeds (mean ± SD):

| Model | Features | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| SHAP-LightGBM (proposed) | 20 | 99.781 ± 0.020 | 99.977 ± 0.020 | 99.513 ± 0.032 | 99.744 ± 0.024 |
| LightGBM, all features | 24 | 99.781 ± 0.020 | 99.977 ± 0.020 | 99.513 ± 0.032 | 99.744 ± 0.024 |

These are the figures the paper reports for its own runs. `run_10seeds.py` and `rerun_all.py` produce them, and the per-seed rows behind them are in `results/pipeline/`.

## Notes on reproduction

- Tables 11 and 12 reproduce from the shipped snapshots. The PhiUSIIL release is fixed, so `exp1.py` gives the same numbers on every download.
- `exp2.py` and `exp2b.py` rebuild the second corpus from the live PhishTank and Tranco feeds, so their numbers move as those feeds roll. On 2026-12-11 a fresh PhishTank feed (42,232 verified URLs, against 42,236 at snapshot time) changed the reverse-transfer F1 from 20.96% to 61.99% for variant A and from 99.47% to 98.64% for variant B. Use `reproduce_table12.py` for the reported figures.
- `data/corpus2_www.csv` is derived deterministically from `data/corpus2.csv` (its 10,000 phishing URLs) and the Tranco top-10,000 domains, so the www variant is reproducible from the snapshots alone.

## Seeds

The ten seeds are 42, 7, 2026, 13, 101, 555, 1234, 2024, 3141 and 2718. A seed drives both the split and the model's `random_state`, so one seed reproduces one complete run. Table 11's rule and logistic rows use the first three seeds; every other table uses all ten.

## Recorded outputs

`results/` holds the benchmark-analysis files, and `results/pipeline/` the per-run files behind Tables 3 to 10: one row per model per seed for the six model families (`models24.csv`, `models50.csv`), the feature-set ablation, the k sweep, the hyperparameter grid, the error counts by URL length, the per-seed SHAP ranking, the SHAP-guided run with TP, FP, FN and TN, and `stats.json` with every derived statistic.

Three things are deliberately not in the repository because the scripts regenerate them: the PhiUSIIL dataset itself (public on UCI, fetched by `get_data.py`), the cached feature arrays `X24.npy` and `y.npy` (about 45 MB, rebuilt on the first run), and the ten per-URL error listings `results/pipeline/errors_seed<seed>.csv` (about 2 MB each, written by the error stage).

## Environment

The benchmark analysis was verified with Python 3.10.12, pandas 2.2.3, numpy 2.1.3 and scikit-learn 1.7.2 on a laptop CPU; experiment 1 runs in about 25 s and the transfer experiments in under 10 s each. The pipeline was run with Python 3.10.12, LightGBM 4.7.0, SHAP 0.49.1, XGBoost 3.2.0, CatBoost 1.2.10, scikit-learn 1.7.2, pandas 2.3.3, numpy 2.2.6 and scipy 1.15.3, pinned in `requirements-pipeline.txt`. `SEEDS_AND_COMMANDS.md` records the runtimes.

## Citation

```bibtex
@unpublished{eltoukhy2026shap,
  title  = {An Explainable {SHAP}-Guided {LightGBM} Framework for Phishing {URL}
            Detection in {QR} Code and {NFC} Applications},
  author = {Eltoukhy, Ahmed E. and Kaseb, Moustafa R.},
  year   = {2026},
  note   = {Submitted}
}
```

`CITATION.cff` carries the same record in machine-readable form.

## Licence

Code is released under the MIT licence (`LICENSE`). The data are not covered by that licence: PhiUSIIL is distributed by the UCI Machine Learning Repository, the PhishTank feed under PhishTank's terms, and the Tranco list under the terms of its providers. Keep their attribution when you redistribute the snapshots.

## Caution

`data/corpus2.csv` and `data/corpus2_www.csv` contain live phishing URLs. They are text samples for training and testing. Do not open them in a browser.
