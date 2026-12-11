"""Fixed-seed re-run of the paper's SHAP-guided LightGBM pipeline on PhiUSIIL.

Protocol (Section 4.1, 4.8 of the manuscript):
  stratified 70/15/15 split, ten seeds, same split for every model
  preliminary LightGBM on all 24 URL-string features (train partition only)
  SHAP (TreeSHAP) on a random sample of 800 training URLs
  top 20 features by mean |SHAP| retained
  final LightGBM, num_leaves=31, n_estimators=160, learning_rate=0.07, threshold 0.5
  metrics on the held-out test partition; phishing is the positive class (dataset label 0)
"""
import json, time, sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from features24 import feats24, NAMES

SEEDS = [42, 7, 2026, 13, 101, 555, 1234, 2024, 3141, 2718]
LGB_PARAMS = dict(num_leaves=31, n_estimators=160, learning_rate=0.07,
                  objective='binary', n_jobs=4, verbose=-1)

DATA = 'PhiUSIIL_Phishing_URL_Dataset.csv'
t0 = time.time()
df = pd.read_csv(DATA, usecols=['URL', 'label'])
print('rows', len(df), df.label.value_counts().to_dict(), flush=True)
import os
y = df.label.values                      # 1 = legitimate, 0 = phishing
if os.path.exists('./X24.npy'):
    X = np.load('./X24.npy')
    print('features cached', X.shape, flush=True)
else:
    X = np.array([feats24(u) for u in df.URL.tolist()], dtype=float)
    np.save('./X24.npy', X); np.save('./y.npy', y)
    print('features', X.shape, 'extracted in %.0fs' % (time.time() - t0), flush=True)

POS = 0   # phishing is the positive class, as in the paper's confusion matrix


def metrics(yt, yp):
    return dict(
        accuracy=accuracy_score(yt, yp) * 100,
        precision=precision_score(yt, yp, pos_label=POS, zero_division=0) * 100,
        recall=recall_score(yt, yp, pos_label=POS, zero_division=0) * 100,
        f1=f1_score(yt, yp, pos_label=POS, zero_division=0) * 100,
        tp=int(((yt == POS) & (yp == POS)).sum()),
        fp=int(((yt != POS) & (yp == POS)).sum()),
        fn=int(((yt == POS) & (yp != POS)).sum()),
        tn=int(((yt != POS) & (yp != POS)).sum()),
        n_test=len(yt),
    )


raw, sel_rows, best20 = [], [], None
for seed in SEEDS:
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)

    # preliminary model on all 24 features, SHAP on 800 training URLs
    pre = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS).fit(X[tr], y[tr])
    rs = np.random.RandomState(seed)
    samp = rs.choice(tr, size=800, replace=False)
    sv = shap.TreeExplainer(pre).shap_values(X[samp])
    if isinstance(sv, list):            # older SHAP returns one array per class
        sv = sv[1]
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mean_abs)
    top20 = [NAMES[i] for i in order[:20]]
    if best20 is None:
        best20 = top20
    for rank, i in enumerate(order, 1):
        sel_rows.append(dict(seed=seed, rank=rank, feature=NAMES[i], mean_abs_shap=float(mean_abs[i])))

    # final model: SHAP top 20, and full 24 for the "identical predictions" check
    m20 = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS).fit(X[tr][:, order[:20]], y[tr])
    m24 = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS).fit(X[tr], y[tr])
    p20 = m20.predict(X[te][:, order[:20]])
    p24 = m24.predict(X[te])
    r = dict(seed=seed, model='SHAP-LightGBM (20)', **metrics(y[te], p20))
    r24 = dict(seed=seed, model='LightGBM (24)', **metrics(y[te], p24))
    r['same_predictions_as_24'] = bool((p20 == p24).all())
    raw += [r, r24]
    print('seed %-5s acc %.4f prec %.4f rec %.4f f1 %.4f  (%.0fs)' %
          (seed, r['accuracy'], r['precision'], r['recall'], r['f1'], time.time() - t0), flush=True)

raw = pd.DataFrame(raw)
raw.to_csv('./results/pipeline/results_10seeds_raw.csv', index=False)
pd.DataFrame(sel_rows).to_csv('./results/pipeline/shap_selection.csv', index=False)

summ = raw.groupby('model').agg(
    accuracy=('accuracy', 'mean'), accuracy_sd=('accuracy', 'std'),
    precision=('precision', 'mean'), precision_sd=('precision', 'std'),
    recall=('recall', 'mean'), recall_sd=('recall', 'std'),
    f1=('f1', 'mean'), f1_sd=('f1', 'std')).round(4)
summ.to_csv('./results/pipeline/results_10seeds_summary.csv')
print(summ.to_string(), flush=True)
print('identical predictions 20 vs 24:', raw[raw.model.str.startswith('SHAP')].same_predictions_as_24.tolist(), flush=True)
print('top-20 for seed 42:', best20, flush=True)
print('total %.0fs' % (time.time() - t0), flush=True)
