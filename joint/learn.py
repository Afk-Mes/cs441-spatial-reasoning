"""Fit only on exported development rows. Never deserialize a foreign model."""
from itertools import combinations
from pathlib import Path
import time
import joblib
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from stm.io import atomic,read_json,save_json,digest
from stm.v02.classification import fit_temperature
from .rgb import VOC
from .export import export

def features(obs,context='plain'):
    raw=np.array([o['visual_embedding'] for o in obs]).reshape(-1,384)
    if context=='plain' or not len(obs): return raw
    pos=np.array([o['spatial_position'] for o in obs])
    dist=np.linalg.norm(pos[:,None]-pos,axis=2)
    np.fill_diagonal(dist,np.inf)
    neighbors=dist.argsort()[:,:min(2,len(obs)-1)]
    nearby=raw[neighbors,:32].mean(1) if len(obs)>1 else np.zeros((1,32))
    extra=[nearby,pos]
    if context=='global':
        extra.append((raw[:,:32].sum(0)-raw[:,:32])/max(1,len(obs)-1))
    return np.column_stack([raw]+extra)

def geometry(o):
    l,t,r,b=o['normalized_bbox']
    x,y=o['spatial_position']
    return np.array([o['predicted_relative_depth'] or 0.,x,y,np.log((r-l)*(b-t)),b,t])

def data(root,records,context):
    X,Y,T,D=[],[],[],[]
    for record in records:
        obs=read_json(root/'features'/(record['view']+'.json'))['doc']['objects']
        emb=features(obs,context)
        for j,label,z in record['labels']:
            X.append(emb[j])
            Y.append(label)
            T.append(record['tier'])
        for (i,_,a),(j,_,b) in combinations(record['labels'],2):
            if abs(a-b)>=.32:
                D.append((geometry(obs[i])-geometry(obs[j]))*np.sign(a-b))
    return tuple(map(np.asarray,[X,Y,T,D]))

def classifier(x,y,xc,yc,seed):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.08,random_state=seed,max_iter=240))
    model.fit(x,y)
    if len(model.classes_)!=len(VOC): raise ValueError('training vocabulary incomplete')
    temp=fit_temperature(model.decision_function(xc),yc)
    return model,temp

def distribution(bundle,obs,context='plain',calibrated=True):
    if not obs: return []
    model,t=bundle[context]
    return softmax(model.decision_function(features(obs,context if context in ('local','global') else 'plain'))/(t if calibrated else 1.),axis=1)

def fit(root,controller=None):
    train=export(root,'development')
    cal=export(root,'validation')
    if {r['family'] for r in train}&{r['family'] for r in cal}: raise ValueError('overlap')
    stats={}
    bundle={}
    for context in ('global','local','plain'):
        x,y,t,d=data(root,train,context)
        xc,yc,_,_=data(root,cal,context)
        start=time.perf_counter()
        bundle[context]=classifier(x,y,xc,yc,73)
        stats[context]=dict(temperature=bundle[context][1],seconds=time.perf_counter()-start)
    rank=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=.1,fit_intercept=False))
    rank.fit(np.vstack([d,-d]),np.repeat([1,0],len(d)))
    bundle['rank']=rank[-1].coef_[0]/rank[0].scale_
    stats.update(train=len(y),calibration=len(yc),pairs=len(d),rank=bundle['rank'].tolist(),
                 counts=np.bincount(y).tolist(),vocab=VOC)
    if controller: controller(x,y,t,xc,yc,bundle,stats)
    with atomic(root/'training/models.joblib','wb') as f: joblib.dump(bundle,f)
    stats['checkpoint']=digest(root/'training/models.joblib')
    save_json(root/'training/fit.json',stats)
    return stats

if __name__=='__main__':
    from .curriculum import curriculum
    import sys
    print(fit(Path(sys.argv[1]),curriculum))
