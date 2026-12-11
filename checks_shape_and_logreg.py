"""Cross-checks used in the seed-protocol report.

1. Shape rule (https://www.<domain>/) over the same ten seeds, phishing as positive class.
2. Logistic regression on the archive's 26 generic URL-string features, seeds 42, 7, 2026.
Both use the identical split calls as run_10seeds.py.
"""
import re, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from features import feats

SEEDS = [42, 7, 2026, 13, 101, 555, 1234, 2024, 3141, 2718]
SHAPE = re.compile(r'^https://www\.[^/]+/?$')
y = np.load('./y.npy')
urls = pd.read_csv('PhiUSIIL_Phishing_URL_Dataset.csv',
                   usecols=['URL']).URL.tolist()


def M(yt, yp):
    return dict(accuracy=accuracy_score(yt, yp) * 100,
                precision=precision_score(yt, yp, pos_label=0, zero_division=0) * 100,
                recall=recall_score(yt, yp, pos_label=0, zero_division=0) * 100,
                f1=f1_score(yt, yp, pos_label=0, zero_division=0) * 100)


def splits(seed):
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return tr, va, te


rows = []
for s in SEEDS:
    tr, va, te = splits(s)
    p = np.array([1 if SHAPE.match(str(urls[i]).strip()) else 0 for i in te])
    rows.append(dict(seed=s, **M(y[te], p)))
pd.DataFrame(rows).to_csv('./results/shape_rule_10seeds.csv', index=False)

X26 = np.array([feats(u) for u in urls], dtype=float)
rows = []
for s in [42, 7, 2026]:
    tr, va, te = splits(s)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(X26[tr], y[tr])
    rows.append(dict(seed=s, **M(y[te], lr.predict(X26[te]))))
pd.DataFrame(rows).to_csv('./results/logreg26_3seeds.csv', index=False)
print('written')
