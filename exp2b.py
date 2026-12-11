import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from features import feats, shape_rule
pt=pd.read_csv('pt.csv', usecols=['url','verified'])
pos=pt['url'].dropna().drop_duplicates().tolist()
tr=pd.read_csv('top-1m.csv', header=None, names=['rank','domain']).sort_values('rank')
dom=tr['domain'].head(20000).astype(str).tolist()
rng=np.random.RandomState(42); k=10000
pi=rng.choice(len(pos),k,replace=False)
neg=['https://www.%s/'%d for d in dom[:k]]
urls2=[pos[i] for i in pi]+neg
y2=np.array([0]*k+[1]*k)
X2=np.array([feats(u) for u in urls2])
X=np.load('X_phiusiil.npy'); y=np.load('y_phiusiil.npy')
idx=np.arange(len(y)); tr_i,te_i=train_test_split(idx,test_size=0.30,stratify=y,random_state=42)
va_i,te_i=train_test_split(te_i,test_size=0.50,stratify=y[te_i],random_state=42)
rows=[]
def ev(n,yt,yp):
    rows.append(dict(setting=n,n_test=len(yt),accuracy=accuracy_score(yt,yp),
      precision=precision_score(yt,yp,zero_division=0),recall=recall_score(yt,yp,zero_division=0),
      f1=f1_score(yt,yp,zero_division=0)))
lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)).fit(X[tr_i],y[tr_i])
gb=HistGradientBoostingClassifier(max_iter=200,random_state=42).fit(X[tr_i],y[tr_i])
pA=np.array([shape_rule(u) for u in urls2]); ev('ruleA on corpus2-www',y2,pA)
ev('transfer: LR PhiUSIIL -> corpus2-www',y2,lr.predict(X2))
ev('transfer: HistGB PhiUSIIL -> corpus2-www',y2,gb.predict(X2))
tr2,te2=train_test_split(np.arange(len(y2)),test_size=0.30,stratify=y2,random_state=42)
lr2=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)).fit(X2[tr2],y2[tr2])
gb2=HistGradientBoostingClassifier(max_iter=200,random_state=42).fit(X2[tr2],y2[tr2])
ev('in-domain: LR corpus2-www -> corpus2-www',y2[te2],lr2.predict(X2[te2]))
ev('transfer: LR corpus2-www -> PhiUSIIL test',y[te_i],lr2.predict(X[te_i]))
ev('transfer: HistGB corpus2-www -> PhiUSIIL test',y[te_i],gb2.predict(X[te_i]))
res=pd.DataFrame(rows); res.to_csv('results_exp2b.csv',index=False)
pd.set_option('display.width',200); print(res.to_string(index=False))
df=pd.read_csv('PhiUSIIL_Phishing_URL_Dataset.csv', usecols=['URL','label'])
leg=df[df.label==1]['URL']; ph=df[df.label==0]['URL']
print('shape share legit %.4f phish %.4f'%(np.mean([shape_rule(u) for u in leg]), np.mean([shape_rule(u) for u in ph])))
print('https share legit %.4f phish %.4f'%(leg.str.startswith('https').mean(), ph.str.startswith('https').mean()))
print('www share legit %.4f phish %.4f'%(leg.str.contains('://www.').mean(), ph.str.contains('://www.').mean()))
print('mean len legit %.1f phish %.1f'%(leg.str.len().mean(), ph.str.len().mean()))
