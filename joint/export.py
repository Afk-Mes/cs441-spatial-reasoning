"""Evaluator and training-side access. Never supply records to the solver."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from stm.io import read_json,read_jsonl,save_json
from .rgb import VOC,point

def truth(root,view):
    d=read_json(root/'private_truth/views'/view/'view.json')
    return [(o['color'],o['category'],[x/d['render']['size'] for x in o['visible_bbox']],o['median_visible_depth'])
            for o in d['objects'] if o['visible_pixels']>=90 and o['median_visible_depth'] is not None]

def match(obs,gt):
    if not obs or not gt: return {},0
    a=np.array([o['normalized_bbox'] for o in obs])[:,None]
    b=np.array([g[2] for g in gt])
    inter=np.maximum(0,np.minimum(a[...,2:],b[:,2:])-np.maximum(a[...,:2],b[:,:2])).prod(-1)
    iou=inter/((a[...,2:]-a[...,:2]).prod(-1)+(b[:,2:]-b[:,:2]).prod(-1)-inter)
    rows,cols=linear_sum_assignment(-((iou>=.5)*100+iou))
    matches={int(j):int(i) for i,j in zip(rows,cols) if iou[i,j]>=.5}
    return matches,int((iou.max(1)>=.5).sum())-len(matches)

def export(root,split):
    if split not in ('development','validation'): raise ValueError('withheld split')
    records=[]
    for v in read_jsonl(root/'private_truth/views_index.jsonl'):
        if v['split']!=split: continue
        view=v['view_id']
        obs=read_json(root/'features'/(view+'.json'))['doc']['objects']
        gt=truth(root,view)
        m,_=match(obs,gt)
        records.append(dict(view=view,family=v['family_id'],tier=v['tier'],
                            labels=[[j,VOC.index(gt[i][1]),gt[i][3]] for i,j in m.items()]))
    save_json(root/'training'/(split+'.json'),records)
    return records
