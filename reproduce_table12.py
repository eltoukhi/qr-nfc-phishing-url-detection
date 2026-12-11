"""Reproduce the cross-dataset transfer table (Table 12 of the paper) from the
frozen URL snapshots in data/.

exp2.py and exp2b.py rebuild the second corpus from whatever the PhishTank and
Tranco feeds return at run time, so their numbers move as the feeds change.
This script reads the two frozen snapshots instead:

    data/corpus2.csv      10,000 verified PhishTank phishing URLs + 10,000 Tranco
                          top-20,000 domains written as https://<domain>
    data/corpus2_www.csv  the same 10,000 phishing URLs + the Tranco top-10,000
                          domains written as https://www.<domain>/

It also needs PhiUSIIL_Phishing_URL_Dataset.csv in the repository root
(python get_data.py fetches it).

Usage:
    python reproduce_table12.py [--data-dir .]

Writes results/table12_reproduced.csv and prints the table.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import feats, shape_rule

SEED = 42


def score(y_true, y_pred):
    return dict(
        accuracy=accuracy_score(y_true, y_pred) * 100,
        precision=precision_score(y_true, y_pred, zero_division=0) * 100,
        recall=recall_score(y_true, y_pred, zero_division=0) * 100,
        f1=f1_score(y_true, y_pred, zero_division=0) * 100,
    )


def models():
    return [
        ("logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))),
        ("gradient boosting", HistGradientBoostingClassifier(max_iter=200, random_state=SEED)),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    args = ap.parse_args()
    root = os.path.abspath(args.data_dir)

    phiusiil_path = os.path.join(root, "PhiUSIIL_Phishing_URL_Dataset.csv")
    if not os.path.exists(phiusiil_path):
        raise SystemExit("PhiUSIIL dataset not found at %s - run python get_data.py first" % phiusiil_path)

    df = pd.read_csv(phiusiil_path, usecols=["URL", "label"])
    X = np.array([feats(u) for u in df.URL.tolist()], dtype=float)
    y = df.label.values
    idx = np.arange(len(y))
    tr_i, te_i = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va_i, te_i = train_test_split(te_i, test_size=0.50, stratify=y[te_i], random_state=SEED)

    corpora = {}
    for tag, fname in [("corpus2", "corpus2.csv"), ("corpus2-www", "corpus2_www.csv")]:
        c = pd.read_csv(os.path.join(root, "data", fname))
        corpora[tag] = (c.url.tolist(), np.array([feats(u) for u in c.url.tolist()], dtype=float),
                        c.label.values)

    rows = []

    for mname, clf in models():
        clf.fit(X[tr_i], y[tr_i])
        rows.append(dict(setting="in-domain: %s on PhiUSIIL" % mname, n_test=len(te_i),
                         **score(y[te_i], clf.predict(X[te_i]))))
        for tag, (urls, Xc, yc) in corpora.items():
            rows.append(dict(setting="transfer: %s PhiUSIIL -> %s" % (mname, tag), n_test=len(yc),
                             **score(yc, clf.predict(Xc))))

    for tag, (urls, Xc, yc) in corpora.items():
        rows.append(dict(setting="rule: https://www.<domain>/ shape on %s" % tag, n_test=len(yc),
                         **score(yc, np.array([shape_rule(u) for u in urls]))))
        tr2, te2 = train_test_split(np.arange(len(yc)), test_size=0.30, stratify=yc, random_state=SEED)
        for mname, clf in models():
            clf.fit(Xc[tr2], yc[tr2])
            rows.append(dict(setting="in-domain: %s on %s" % (mname, tag), n_test=len(te2),
                             **score(yc[te2], clf.predict(Xc[te2]))))
            rows.append(dict(setting="transfer: %s %s -> PhiUSIIL test" % (mname, tag),
                             n_test=len(te_i), **score(y[te_i], clf.predict(X[te_i]))))

    res = pd.DataFrame(rows)[["setting", "n_test", "accuracy", "precision", "recall", "f1"]]
    os.makedirs("results", exist_ok=True)
    res.to_csv("results/table12_reproduced.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False, float_format=lambda v: "%.2f" % v))
    print("\nwrote results/table12_reproduced.csv")


if __name__ == "__main__":
    main()
