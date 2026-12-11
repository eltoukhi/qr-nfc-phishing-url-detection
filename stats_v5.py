"""Compute every statistic the v5 prose and tables need, into one JSON."""
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, t as tdist

V = './results/pipeline/'
SEEDS = [42, 7, 2026, 13, 101, 555, 1234, 2024, 3141, 2718]
out = {}


def ms(x):
    return dict(mean=float(np.mean(x)), sd=float(np.std(x, ddof=1)))


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, ix in enumerate(order):
        v = min(1.0, (m - i) * p[ix])
        run = max(run, v)
        adj[ix] = run
    return adj


def wil(a, b):
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return 1.0


# ---------- Tables 3 and 4 ----------
m24 = pd.read_csv(V + 'models24.csv')
piv = m24.pivot(index='seed', columns='model', values='f1').loc[SEEDS]
prop = 'SHAP-LightGBM (20)'
t3 = {}
for name, g in m24.groupby('model'):
    t3[name] = {k: ms(g[k]) for k in ('accuracy', 'precision', 'recall', 'f1')}
    t3[name]['train'] = float(g.train_s.mean())
    t3[name]['infer'] = float(g.infer_ms.mean())
out['table3'] = t3

n = len(SEEDS)
tcrit = tdist.ppf(0.975, n - 1)
t4 = []
bases = ['LightGBM (24)', 'XGBoost (24)', 'Random Forest (24)', 'CatBoost (24)', 'MLP (24)']
p_raw = [wil(piv[prop], piv[b]) for b in bases]
p_holm = holm(p_raw)
lo = piv[prop].mean() - tcrit * piv[prop].std(ddof=1) / np.sqrt(n)
hi = piv[prop].mean() + tcrit * piv[prop].std(ddof=1) / np.sqrt(n)
t4.append(dict(model=prop, ci=(float(lo), float(hi)), delta=0.0, wtl=(0, 0, 0),
               p=None, holm=None, train=t3[prop]['train'], infer=t3[prop]['infer']))
for i, b in enumerate(bases):
    diff = piv[prop] - piv[b]
    w = int((diff > 1e-12).sum()); t = int((diff.abs() <= 1e-12).sum()); l = int((diff < -1e-12).sum())
    t4.append(dict(model=b, ci=None, delta=float(diff.mean()), wtl=(w, t, l),
                   p=p_raw[i], holm=float(p_holm[i]),
                   train=t3[b]['train'], infer=t3[b]['infer']))
out['table4'] = t4

# ---------- Table 5 ----------
m50 = pd.read_csv(V + 'models50.csv')
t5 = {}
p5 = m50.pivot(index='seed', columns='model', values='f1').loc[SEEDS]
p50 = 'SHAP-LightGBM (10)'
b5 = ['LightGBM (50)', 'XGBoost (50)', 'Random Forest (50)', 'CatBoost (50)', 'MLP (50)']
p_raw5 = [wil(p5[p50], p5[b]) for b in b5]
p_holm5 = holm(p_raw5)
for name, g in m50.groupby('model'):
    t5[name] = {k: ms(g[k]) for k in ('accuracy', 'f1')}
    t5[name]['train'] = float(g.train_s.mean()) if 'train_s' in g else 0.0
    t5[name]['infer'] = float(g.infer_ms.mean()) if 'infer_ms' in g else 0.0
for i, b in enumerate(b5):
    t5[b].update(p=p_raw5[i], holm=float(p_holm5[i]), wtl=(
        int((p5[p50] > p5[b] + 1e-12).sum()), int((p5[p50] - p5[b]).abs().le(1e-12).sum()),
        int((p5[p50] < p5[b] - 1e-12).sum())))
out['table5'] = t5

# ---------- Table 6 ----------
ab = pd.read_csv(V + 'ablation.csv')
pa = ab.pivot(index='seed', columns='featureset', values='f1').loc[SEEDS]
t6 = {}
sets = ['All 24 features', 'SHAP top 20', 'LightGBM gain top 20', 'Random 20',
        'Reverse SHAP (bottom 20)']
others = [s for s in sets if s != 'SHAP top 20']
p_raw6 = [wil(pa['SHAP top 20'], pa[s]) for s in others]
p_holm6 = holm(p_raw6)
for s in sets:
    g = ab[ab.featureset == s]
    t6[s] = dict(acc=ms(g.accuracy), f1=ms(g.f1))
for i, s in enumerate(others):
    t6[s].update(delta=float((pa['SHAP top 20'] - pa[s]).mean()),
                 p=p_raw6[i], holm=float(p_holm6[i]))
out['table6'] = t6

# ---------- Tables 7 and 8 ----------
ks = pd.read_csv(V + 'ksweep.csv')
t7 = {int(k): dict(acc=ms(g.accuracy), f1=ms(g.f1), val=float(g.val_f1.mean()))
      for k, g in ks.groupby('k')}
out['table7'] = t7
t8 = []
for lam in (0, 0.001, 0.005, 0.01, 0.05):
    picks = []
    for s, g in ks.groupby('seed'):
        J = g.val_f1 - lam * (g.k / 24.0)
        picks.append(int(g.loc[J.idxmax(), 'k']))
    vals, cnts = np.unique(picks, return_counts=True)
    t8.append(dict(lam=lam, picks={int(v): int(c) for v, c in zip(vals, cnts)}))
out['table8'] = t8

# ---------- Table 9 ----------
hp = pd.read_csv(V + 'hparams.csv')
g = hp.groupby(['leaves', 'trees', 'lr']).f1.mean()
best = g.idxmax()
worst = g.idxmin()
out['table9'] = dict(best=dict(leaves=int(best[0]), trees=int(best[1]), lr=float(best[2]), f1=float(g.max())),
                     orig_cfg=dict(leaves=31, trees=160, lr=0.07, f1=float(g.loc[(31, 160, 0.07)])),
                     worst=dict(leaves=int(worst[0]), trees=int(worst[1]), lr=float(worst[2]), f1=float(g.min())),
                     orig=float(g.loc[(31, 160, 0.07)]), n=int(len(g)),
                     per_seed_mean=float(hp.groupby('seed').f1.mean().mean()))

# ---------- Table 10 ----------
er = pd.read_csv(V + 'errors.csv')
e = er[er.seed == 42]
out['table10'] = dict(rows=[dict(lo=int(r.lo), hi=int(r.hi), n=int(r.n_test), fp=int(r.fp), fn=int(r.fn))
                            for r in e.itertuples()],
                      fp=int(e.fp.sum()), fn=int(e.fn.sum()),
                      all_short=bool((e[e.lo >= 61].fp.sum() + e[e.lo >= 61].fn.sum()) == 0))

json.dump(out, open(V + 'stats.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('table9', 'table8', 'table10')}, indent=1)[:1500])
print('written stats.json')
