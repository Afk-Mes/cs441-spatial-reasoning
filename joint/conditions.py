"""Policy names are fixed before confirmation. No questions enter this module."""
import numpy as np
from .learn import distribution,geometry
from .rgb import VOC
from .solver import pack

BUDGET={'K2':(1,2,2),'K4':(1,4,2),'B1':(1,100,6),'B7':(3,100,3),'B2':(99,100,6)}
POLICIES=['U','B1','B2','uncal','B3','B4','B5','rank','vertical','size','shuffle','flat','K2','K4','B7']
POLICIES += [p+str(s) for p in ['random','fixed','adaptive'] for s in (73,149,281)]

def nodes(obs,bundle,key):
    if key=='U':
        prob=[o['full_category_probability'] for o in obs]
    else:
        kind={'B3':'local','B4':'global','B5':'global'}.get(key,key if key.startswith(('random','fixed','adaptive')) else 'plain')
        prob=[dict(zip(VOC,row.tolist())) for row in distribution(bundle,obs,kind,key!='uncal')]
    d=[o['predicted_relative_depth'] if o['predicted_relative_depth'] is not None else 0. for o in obs]
    if key=='shuffle': np.random.default_rng(73).shuffle(d)
    if key=='flat': d=[0.]*len(obs)
    if key=='vertical': d=[-geometry(o)[2] for o in obs]
    if key=='size': d=[-geometry(o)[3] for o in obs]
    if key in ('rank','B5'): d=[float(geometry(o)@bundle['rank']) for o in obs]
    return [(o['color'],*o['spatial_position'],z,p) for o,z,p in zip(obs,d,prob)]

def encode(obs,bundle,key):
    return pack(nodes(obs,bundle,key),*BUDGET.get(key,(99,100,6)))
