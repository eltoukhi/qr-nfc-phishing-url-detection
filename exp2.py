import pandas as pd, numpy as np, time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from features import feats, shape_rule

t0=time.time()
pt=pd.read_csv('pt.csv', usecols=['url','verified','online'])
pt=pt[pt['verified'].astype(str).str.lower()=='yes']
pos=pt['url'].dropna().drop_duplicates().tolist()
print('phishtank verified urls', len(pos))
tr=pd.read_csv('top-1m.csv', header=None, names=['rank','domain']).sort_values('rank')
neg=['https://'+d for d in tr['domain'].head(20000).tolist()]
print('tranco negatives available', len(neg))
rng=np.random.RandomState(42)
k=min(len(pos), 10000)
pi=rng.choice(len(pos), k, replace=False); ni=rng.choice(len(neg), k, replace=False)
pos_s=[pos[i] for i in pi]; neg_s=[neg[i] for i in ni]
urls2=pos_s+neg_s
y2=np.array([0]*len(pos_s)+[1]*len(neg_s))
X2=np.array([feats(u) for u in urls2], dtype=float)
print('corpus2', X2.shape, 'legit', int(y2.sum()))
np.save('X2.npy', X2); np.save('y2.npy', y2)
pd.DataFrame({'url':urls2,'label':y2}).to_csv('corpus2.csv', index=False)
pA=np.array([shape_rule(u) for u in urls2])
print('ruleA on corpus2: acc %.4f f1 %.4f flagged_legit %.4f true_legit %.4f'%(
    accuracy_score(y2,pA), f1_score(y2,pA,zero_division=0), pA.mean(), y2.mean()))

X=np.load('X_phiusiil.npy'); y=np.load('y_phiusiil.npy')
idx=np.arange(len(y))
tr_i,te_i=train_test_split(idx, test_size=0.30, stratify=y, random_state=42)
va_i,te_i=train_test_split(te_i, test_size=0.50, stratify=y[te_i], random_state=42)
rows=[]
def ev(name, ytrue, ypred, note=''):
    rows.append(dict(setting=name, n_test=len(ytrue), accuracy=accuracy_score(ytrue,ypred),
        precision=precision_score(ytrue,ypred,zero_division=0), recall=recall_score(ytrue,ypred,zero_division=0),
        f1=f1_score(ytrue,ypred,zero_division=0), note=note))
lr=make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(X[tr_i], y[tr_i])
ev('in-domain: LR PhiUSIIL -> PhiUSIIL test', y[te_i], lr.predict(X[te_i]))
gb=HistGradientBoostingClassifier(max_iter=200, random_state=42).fit(X[tr_i], y[tr_i])
ev('in-domain: HistGB PhiUSIIL -> PhiUSIIL test', y[te_i], gb.predict(X[te_i]))
ev('transfer: LR PhiUSIIL -> corpus2', y2, lr.predict(X2))
ev('transfer: HistGB PhiUSIIL -> corpus2', y2, gb.predict(X2))
tr2,te2=train_test_split(np.arange(len(y2)), test_size=0.30, stratify=y2, random_state=42)
lr2=make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(X2[tr2], y2[tr2])
ev('transfer: LR corpus2 -> PhiUSIIL test', y[te_i], lr2.predict(X[te_i]))
gb2=HistGradientBoostingClassifier(max_iter=200, random_state=42).fit(X2[tr2], y2[tr2])
ev('transfer: HistGB corpus2 -> PhiUSIIL test', y[te_i], gb2.predict(X[te_i]))
ev('in-domain: LR corpus2 -> corpus2 test', y2[te2], lr2.predict(X2[te2]))
res=pd.DataFrame(rows); res.to_csv('results_exp2.csv', index=False)
pd.set_option('display.width',200)
print(res.to_string(index=False))
print('total %.0fs'%(time.time()-t0))
