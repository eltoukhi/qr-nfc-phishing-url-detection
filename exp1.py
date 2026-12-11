import pandas as pd, numpy as np, json, time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from features import feats, shape_rule, NAMES

t0=time.time()
df=pd.read_csv('PhiUSIIL_Phishing_URL_Dataset.csv', usecols=['URL','label'])
print('rows', len(df), df.label.value_counts().to_dict())
X=np.array([feats(u) for u in df.URL.tolist()], dtype=float)
y=df.label.values
np.save('X_phiusiil.npy', X); np.save('y_phiusiil.npy', y)
df[['URL','label']].to_csv('phiusiil_urls.csv', index=False)
print('features', X.shape, 'in %.1fs'%(time.time()-t0))

def report(name, ytrue, ypred):
    return dict(model=name, accuracy=accuracy_score(ytrue,ypred), precision=precision_score(ytrue,ypred,zero_division=0),
                recall=recall_score(ytrue,ypred,zero_division=0), f1=f1_score(ytrue,ypred,zero_division=0))

rows=[]; seeds=[42,7,2026]
urls=df.URL.tolist()
for seed in seeds:
    idx=np.arange(len(df))
    tr,te=train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va,te=train_test_split(te, test_size=0.50, stratify=y[te], random_state=seed)
    # rule A
    predA=np.array([shape_rule(u) for u in (urls[i] for i in te)])
    r=report('ruleA_www_shape', y[te], predA); r['seed']=seed; rows.append(r)
    # rule B: shape OR length<=T, T fitted on validation
    best=(0,None)
    Lva=np.array([len(urls[i]) for i in va]); pv=np.array([shape_rule(urls[i]) for i in va])
    for T in np.percentile(Lva, np.arange(1,100,1)):
        p=np.maximum(pv, (Lva<=T).astype(int))
        s=f1_score(y[va],p,zero_division=0)
        if s>best[0]: best=(s,T)
    T=best[1]
    Lte=np.array([len(urls[i]) for i in te])
    predB=np.maximum(np.array([shape_rule(urls[i]) for i in te]), (Lte<=T).astype(int))
    r=report('ruleB_www_or_len<=%d'%T, y[te], predB); r['seed']=seed; rows.append(r)
    # model C: logistic regression on generic features
    sc=make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    sc.fit(X[tr], y[tr]); r=report('logreg_generic', y[te], sc.predict(X[te])); r['seed']=seed; rows.append(r)
    # model D: gradient boosting on same features
    gb=HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    gb.fit(X[tr], y[tr]); r=report('histgb_generic', y[te], gb.predict(X[te])); r['seed']=seed; rows.append(r)
    print('seed',seed,'done %.0fs'%(time.time()-t0))

res=pd.DataFrame(rows)
res.to_csv('results_exp1_raw.csv', index=False)
agg=res.groupby('model').agg(accuracy=('accuracy','mean'), accuracy_sd=('accuracy','std'),
    precision=('precision','mean'), recall=('recall','mean'), f1=('f1','mean'), f1_sd=('f1','std')).reset_index()
agg.to_csv('results_exp1.csv', index=False)
print(agg.to_string(index=False))
print('total %.0fs'%(time.time()-t0))
