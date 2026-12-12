"""Frozen image-only perception. No dataset or problem metadata."""
import colorsys
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy import ndimage
from stm.inference import Encoder, pool_masks
from stm.io import read_json, digest, save_json
from .weights import acquire
from examiner.world import PALETTE, CATEGORIES
from examiner.adapters import validate_stm

VOC = sorted(set(sum(CATEGORIES.values(), [])))
COLORS = list(PALETTE)
HUES = np.array([colorsys.rgb_to_hsv(*(np.array(c)**(1/2.2)))[0] for c in PALETTE.values()])

def hue_index(h):
    d = abs(h[...,None]-HUES)
    return np.minimum(d,1-d).argmin(-1)

def masks(image):
    hsv = np.array(image.convert('HSV')) / 255
    idx = hue_index(hsv[:,:,0])
    for i,name in enumerate(COLORS):
        mask = (idx==i) & (hsv[:,:,1]>.34) & (hsv[:,:,2]>.16)
        labels,n = ndimage.label(ndimage.binary_opening(mask))
        if n:
            sizes = np.bincount(labels.ravel())[1:]
            if sizes.max()>=36:
                yield name, labels==1+sizes.argmax()

def bounds(mask):
    y,x = np.where(mask)
    h,w = mask.shape
    return [x.min()/w,y.min()/h,(x.max()+1)/w,(y.max()+1)/h]

def point(box):
    return [(box[0]+box[2])/2,(box[1]+box[3])/2]

def node(i,color,box,depth,vector,confidence,prob):
    top = sorted(prob,key=prob.get,reverse=True)[:3]
    return dict(opaque_object_id=f'p{i}',color=color,normalized_bbox=box,
                spatial_position=point(box),predicted_relative_depth=depth,
                detection_confidence=confidence,visual_embedding=vector.tolist(),
                full_category_probability=prob,top_k_category_candidates=top,
                residual_probability_mass=max(0.,1-sum(prob[k] for k in top)),
                provenance='RGB',unknown_or_rejection_probability=None,
                optional_mask_reference=None,depth_uncertainty=None)

def envelope(image,obs,model,vocab):
    edges=[]
    for a in obs:
        for b in obs:
            if a['spatial_position'][0]<b['spatial_position'][0]:
                edges.append(dict(source_object_id=a['opaque_object_id'],target_object_id=b['opaque_object_id'],
                                  relation_type='left',relation_probability=1.,geometry_basis='bbox centers'))
    return dict(schema_version='0.3',image_id=hashlib.sha256(image.tobytes()).hexdigest(),
                image_width=image.width,image_height=image.height,model_version=model,
                model_config=dict(vocabulary=vocab),scene_topic_distribution=None,
                resource_metrics={},prediction_status='ok',objects=obs,relations=edges)

def adapter(doc):
    json.dumps(doc,allow_nan=False)
    if doc['schema_version']!='0.3' or min(doc['image_width'],doc['image_height'])<=0 or doc['prediction_status']!='ok':
        raise ValueError('bad envelope')
    for key in ['scene_topic_distribution','resource_metrics','image_id']:
        if key not in doc:
            raise ValueError(key)
    rows=[]
    for o in doc['objects']:
        l,t,r,b=o['normalized_bbox']
        p=o['full_category_probability']
        top=o['top_k_category_candidates']
        if not (0<=l<r<=1 and 0<=t<b<=1 and 0<=o['detection_confidence']<=1
                and abs(sum(p.values())-1)<1e-6 and set(p)==set(doc['model_config']['vocabulary'])
                and abs(sum(p[k] for k in top)+o['residual_probability_mass']-1)<1e-6
                and o['spatial_position']==point(o['normalized_bbox']) and o['provenance']=='RGB'
                and len(o['visual_embedding'])==384):
            raise ValueError('bad node')
        rows.append(dict(id=o['opaque_object_id'],bbox=o['normalized_bbox'],relative_depth=o['predicted_relative_depth'],
                         confidence=o['detection_confidence'],candidates=[dict(label=k,probability=v) for k,v in p.items()]))
    edges=[]
    for e in doc['relations']:
        if not 0<=e['relation_probability']<=1:
            raise ValueError('bad edge')
        edges.append(dict(source=e['source_object_id'],target=e['target_object_id'],relation=e['relation_type'],confidence=e['relation_probability']))
    return validate_stm(dict(objects=rows,relations=edges,model_version=doc['model_version'],resources=doc['resource_metrics']))

def infer(image,encoder):
    image=image.convert('RGB')
    d,f,_,_=encoder.encode(np.array(image))
    regions=list(masks(image))
    vectors=pool_masks(f,[m for _,m in regions])
    obs=[]
    for i,(c,m) in enumerate(regions):
        box=bounds(m)
        z=float(np.median(d[m]))
        obs.append(node(i,c,box,z if np.isfinite(z) else None,vectors[i],1.,dict.fromkeys(VOC,1/len(VOC))))
    return envelope(image,obs,'palette-depth-v1',VOC)


def extract(root):
    engine=Encoder(acquire(), 'depth', dict(threads=2,device='cpu',input_hw=[252,336]))
    out=root/'features'
    version=[digest(f) for f in sorted([*Path('joint').glob('*.py'),*Path('stm').glob('*.py'),Path('examiner/world.py'),Path('requirements.txt')])]
    fun=infer
    for i,path in enumerate(sorted((root/'public_questions/images').glob('*.png'))):
        target=out/(path.stem+'.json')
        key=[digest(path),version]
        if target.exists():
            try:
                old=read_json(target)
                if old['key']==key:
                    adapter(old['doc'])
                    continue
            except (KeyError,ValueError,TypeError):
                pass
        image=Image.open(path).convert('RGB')
        start=time.perf_counter()
        for attempt in range(2):
            try:
                doc=fun(image,engine)
                adapter(doc)
                break
            except (OSError,RuntimeError):
                if attempt: raise
        save_json(target,dict(key=key,seconds=time.perf_counter()-start,doc=doc))
        if i%25==0: print(out,i,len(doc['objects']),flush=True)
