"""Each policy sees the same random warmup and one equally sized second draw."""
import time
import numpy as np
from .learn import classifier

def curriculum(x,y,t,xc,yc,bundle,stats):
    for seed in (73,149,281):
        start=time.perf_counter()
        warm=np.random.default_rng(seed).choice(len(x),len(x))
        pilot,_=classifier(x[warm],y[warm],xc,yc,seed)
        errors=pilot.predict(x)!=y
        tiers,idx,n=np.unique(t,return_inverse=True,return_counts=True)
        rates=np.array([errors[t==k].mean() for k in tiers])
        weights=(.05+rates[idx])/n[idx]
        stats[str(seed)]=dict(tiers=tiers.tolist(),error=rates.tolist(),warmup_seconds=time.perf_counter()-start)
        for policy,p in [('random',np.ones(len(x))/len(x)),('fixed',1/(len(n)*n[idx])),
                         ('adaptive',.25/len(x)+.75*weights/weights.sum())]:
            start=time.perf_counter()
            selected=np.random.default_rng(seed+1).choice(len(x),len(x),p=p)
            rows=np.r_[warm,selected]
            key=policy+str(seed)
            bundle[key]=classifier(x[rows],y[rows],xc,yc,seed)
            stats[key]=dict(histogram=np.bincount(idx[selected]).tolist(),draws=len(rows),
                            iterations=int(bundle[key][0][-1].n_iter_[0]),seconds=time.perf_counter()-start)
