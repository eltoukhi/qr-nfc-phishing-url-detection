"""Rerun every table that depends on the ten splits, on the fixed seeds.

Stages:
  models24  six model families on the 24 URL-string features (Tables 3 and 4)
  models50  the same six on all 50 numeric benchmark features (Table 5)
  ablation  five feature sets over the same splits (Table 6)
  ksweep    top-k SHAP subsets, test and validation F1 (Tables 7 and 8)
  hparams   27 LightGBM configurations on three seeds (Table 9)
  error     misclassified URLs by URL length on the first split (Table 10)

Results are appended to one CSV per stage so a stage can be split across calls.
"""
import argparse, os, time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

SEEDS = [42, 7, 2026, 13, 101, 555, 1234, 2024, 3141, 2718]
OUT = './results/pipeline'
os.makedirs(OUT, exist_ok=True)
POS = 0

LGB = dict(num_leaves=31, n_estimators=160, learning_rate=0.07, objective='binary',
           n_jobs=4, verbose=-1)


def metrics(yt, yp):
    return dict(accuracy=accuracy_score(yt, yp) * 100,
                precision=precision_score(yt, yp, pos_label=POS, zero_division=0) * 100,
                recall=recall_score(yt, yp, pos_label=POS, zero_division=0) * 100,
                f1=f1_score(yt, yp, pos_label=POS, zero_division=0) * 100)


def splits(seed, y):
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return tr, va, te


def load():
    y = np.load('./y.npy')
    X24 = np.load('./X24.npy')
    return y, X24


def load50():
    df = pd.read_csv('PhiUSIIL_Phishing_URL_Dataset.csv')
    cols = [c for c in df.select_dtypes('number').columns if c != 'label']
    assert len(cols) == 50, len(cols)
    X = df[cols].to_numpy(dtype=float)
    y = df['label'].to_numpy()
    return y, X, cols


def shap_top(cols_idx, X, y, tr, seed, n_feat):
    import shap
    pre = lgb.LGBMClassifier(random_state=seed, **LGB).fit(X[tr], y[tr])
    rs = np.random.RandomState(seed)
    samp = rs.choice(tr, size=800, replace=False)
    sv = shap.TreeExplainer(pre).shap_values(X[samp])
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mean_abs)
    return order, mean_abs, pre


def append(path, rows):
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
        key = [c for c in ('stage', 'model', 'seed', 'featureset', 'k', 'leaves', 'trees', 'lr') if c in df.columns]
        if key:
            df = df.drop_duplicates(subset=key, keep='last')
    df.to_csv(path, index=False)
    return len(df)


def stage_models24(seeds):
    y, X24 = load()
    sel = pd.read_csv(OUT + '/shap_selection.csv')
    path = os.path.join(OUT, 'models24.csv')
    rows = []
    for s in seeds:
        tr, va, te = splits(s, y)
        order = sel[sel.seed == s].sort_values('rank').feature.tolist()
        names = list(pd.read_csv(OUT + '/shap_selection.csv').columns)
        from features24 import NAMES
        idx20 = [NAMES.index(f) for f in order[:20]]
        Xtr, Xte = X24[tr], X24[te]
        ytr, yte = y[tr], y[te]

        models = {}
        models['SHAP-LightGBM (20)'] = (lambda: lgb.LGBMClassifier(random_state=s, **LGB), idx20)
        models['LightGBM (24)'] = (lambda: lgb.LGBMClassifier(random_state=s, **LGB), None)
        models['XGBoost (24)'] = (lambda: xgb.XGBClassifier(
            n_estimators=160, max_depth=6, learning_rate=0.07, tree_method='hist',
            n_jobs=4, verbosity=0, random_state=s), None)
        models['Random Forest (24)'] = (lambda: RandomForestClassifier(
            n_estimators=100, n_jobs=4, random_state=s), None)
        models['CatBoost (24)'] = (lambda: CatBoostClassifier(
            iterations=160, depth=6, learning_rate=0.07, verbose=0, thread_count=4,
            random_seed=s), None)
        models['MLP (24)'] = (lambda: make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=200, batch_size=256, random_state=s,
            early_stopping=False)), None)

        for name, (make, cols) in models.items():
            a = Xtr if cols is None else Xtr[:, cols]
            b = Xte if cols is None else Xte[:, cols]
            t0 = time.time()
            m = make().fit(a, ytr)
            train_s = time.time() - t0
            t0 = time.time()
            p = m.predict(b)
            infer_ms = (time.time() - t0) * 1000
            rows.append(dict(stage='models24', model=name, seed=s, n_features=24 if cols is None else 20,
                             train_s=train_s, infer_ms=infer_ms, **metrics(yte, p)))
        print('models24 seed', s, 'done', flush=True)
    print('rows now', append(path, rows), flush=True)


def stage_models50(seeds):
    y, X50, cols = load50()
    path = os.path.join(OUT, 'models50.csv')
    rows = []
    for s in seeds:
        tr, va, te = splits(s, y)
        order, mean_abs, pre = shap_top(None, X50, y, tr, s, 10)
        idx10 = order[:10]
        Xtr, Xte, ytr, yte = X50[tr], X50[te], y[tr], y[te]
        pd.DataFrame(dict(seed=s, rank=np.arange(1, 51), feature=[cols[i] for i in order],
                          mean_abs_shap=mean_abs[order])).to_csv(
            os.path.join(OUT, 'shap50_seed%d.csv' % s), index=False)

        models = {
            'SHAP-LightGBM (10)': (lambda: lgb.LGBMClassifier(random_state=s, **LGB), idx10),
            'LightGBM (50)': (lambda: lgb.LGBMClassifier(random_state=s, **LGB), None),
            'XGBoost (50)': (lambda: xgb.XGBClassifier(
                n_estimators=160, max_depth=6, learning_rate=0.07, tree_method='hist',
                n_jobs=4, verbosity=0, random_state=s), None),
            'Random Forest (50)': (lambda: RandomForestClassifier(
                n_estimators=100, n_jobs=4, random_state=s), None),
            'CatBoost (50)': (lambda: CatBoostClassifier(
                iterations=160, depth=6, learning_rate=0.07, verbose=0, thread_count=4,
                random_seed=s), None),
            'MLP (50)': (lambda: make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=200, batch_size=256, random_state=s,
                early_stopping=False)), None),
        }
        for name, (make, sub) in models.items():
            a = Xtr if sub is None else Xtr[:, sub]
            b = Xte if sub is None else Xte[:, sub]
            m = make().fit(a, ytr)
            rows.append(dict(stage='models50', model=name, seed=s,
                             n_features=50 if sub is None else 10, **metrics(yte, m.predict(b))))
        print('models50 seed', s, 'done', flush=True)
    print('rows now', append(path, rows), flush=True)


def stage_ablation(seeds):
    y, X24 = load()
    from features24 import NAMES
    sel = pd.read_csv(OUT + '/shap_selection.csv')
    path = os.path.join(OUT, 'ablation.csv')
    rows = []
    for s in seeds:
        tr, va, te = splits(s, y)
        order, mean_abs, pre = shap_top(None, X24, y, tr, s, 20)
        gain = pre.booster_.feature_importance(importance_type='gain')
        sets = {
            'All 24 features': np.arange(24),
            'SHAP top 20': order[:20],
            'LightGBM gain top 20': np.argsort(-gain)[:20],
            'Random 20': np.random.RandomState(s).choice(24, 20, replace=False),
            'Reverse SHAP (bottom 20)': order[-20:],
        }
        for name, cols in sets.items():
            m = lgb.LGBMClassifier(random_state=s, **LGB).fit(X24[tr][:, cols], y[tr])
            rows.append(dict(stage='ablation', featureset=name, seed=s, n=len(cols),
                             **metrics(y[te], m.predict(X24[te][:, cols]))))
        print('ablation seed', s, 'done', flush=True)
    print('rows now', append(path, rows), flush=True)


def stage_ksweep(seeds):
    y, X24 = load()
    path = os.path.join(OUT, 'ksweep.csv')
    rows = []
    for s in seeds:
        tr, va, te = splits(s, y)
        order, mean_abs, pre = shap_top(None, X24, y, tr, s, 20)
        for k in (4, 8, 12, 16, 20, 24):
            cols = order[:k]
            m = lgb.LGBMClassifier(random_state=s, **LGB).fit(X24[tr][:, cols], y[tr])
            mt = metrics(y[te], m.predict(X24[te][:, cols]))
            mv = metrics(y[va], m.predict(X24[va][:, cols]))
            rows.append(dict(stage='ksweep', k=k, seed=s, val_f1=mv['f1'], **mt))
        print('ksweep seed', s, 'done', flush=True)
    print('rows now', append(path, rows), flush=True)


def stage_hparams(seeds):
    y, X24 = load()
    sel = pd.read_csv(OUT + '/shap_selection.csv')
    from features24 import NAMES
    path = os.path.join(OUT, 'hparams.csv')
    rows = []
    for s in seeds:
        tr, va, te = splits(s, y)
        order = sel[sel.seed == s].sort_values('rank').feature.tolist()
        cols = [NAMES.index(f) for f in order[:20]]
        for leaves in (15, 31, 63):
            for trees in (80, 160, 320):
                for lr in (0.03, 0.07, 0.15):
                    m = lgb.LGBMClassifier(num_leaves=leaves, n_estimators=trees,
                                           learning_rate=lr, objective='binary', n_jobs=4,
                                           verbose=-1, random_state=s).fit(X24[tr][:, cols], y[tr])
                    rows.append(dict(stage='hparams', seed=s, leaves=leaves, trees=trees, lr=lr,
                                     **metrics(y[te], m.predict(X24[te][:, cols]))))
        print('hparams seed', s, 'done', flush=True)
    print('rows now', append(path, rows), flush=True)


def stage_error(seeds):
    y, X24 = load()
    sel = pd.read_csv(OUT + '/shap_selection.csv')
    from features24 import NAMES
    urls = pd.read_csv('PhiUSIIL_Phishing_URL_Dataset.csv',
                       usecols=['URL']).URL.tolist()
    path = os.path.join(OUT, 'errors.csv')
    rows = []
    for s in seeds:
        tr, va, te = splits(s, y)
        order = sel[sel.seed == s].sort_values('rank').feature.tolist()
        cols = [NAMES.index(f) for f in order[:20]]
        m = lgb.LGBMClassifier(random_state=s, **LGB).fit(X24[tr][:, cols], y[tr])
        p = m.predict(X24[te][:, cols])
        yt = y[te]
        L = np.array([len(urls[i]) for i in te])
        fp = (yt != POS) & (p == POS)
        fn = (yt == POS) & (p != POS)
        bins = [(1, 30), (31, 60), (61, 100), (101, 10 ** 9)]
        for lo, hi in bins:
            sel_b = (L >= lo) & (L <= hi)
            rows.append(dict(stage='error', seed=s, lo=lo, hi=min(hi, 999),
                             n_test=int(sel_b.sum()), fp=int((fp & sel_b).sum()),
                             fn=int((fn & sel_b).sum())))
        pd.DataFrame(dict(seed=s, url=[urls[i] for i in te], len=L, y=yt, pred=p,
                          fp=fp, fn=fn)).to_csv(os.path.join(OUT, 'errors_seed%d.csv' % s),
                                                index=False)
        print('error seed', s, 'fp', int(fp.sum()), 'fn', int(fn.sum()), flush=True)
    print('rows now', append(path, rows), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--seeds', default='')
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else SEEDS
    {'models24': stage_models24, 'models50': stage_models50, 'ablation': stage_ablation,
     'ksweep': stage_ksweep, 'hparams': stage_hparams, 'error': stage_error}[a.stage](seeds)
