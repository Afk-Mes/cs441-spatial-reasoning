"""Public English templates and compact tokens only."""
import re
from math import dist
from .rgb import COLORS,VOC

REF=re.compile(r'\b('+'|'.join(COLORS)+r') ('+'|'.join(VOC)+r')\b')

def pack(nodes,k=99,limit=100,digits=6):
    out=[]
    for c,x,y,z,p in sorted(nodes,key=lambda t:-max(t[4].values()))[:limit]:
        keys=sorted(p,key=p.get,reverse=True)[:k]
        out.append([c,round(x,digits),round(y,digits),round(z,digits),
                    {a:round(p[a],digits) if k>1 else 1 for a in keys}])
    return out

def solve(text,schema,rows):
    opts=schema['options']
    if not rows:
        return 'abstain'
    if 'category “' in text:
        label=text.split('“')[1].split('”')[0]
        return round(sum(p.get(label,0) for _,x,_,_,p in rows if (x<.5)==('left' in text)))
    def ground(name):
        color,kind=name.split()
        return max(rows,key=lambda r:1.2*(r[0]==color)+r[4].get(kind,0))[1:4]
    refs=[' '.join(m) for m in REF.findall(text)]
    if 'How many' in text:
        a,b,r=map(ground,refs)
        return sum(int(((o[0]<r[0]) if 'left' in text else (o[0]>r[0])) and o[2]<r[2]) for o in (a,b))
    if not opts:
        return 'abstain'
    if 'Order these' in text:
        return sorted(opts,key=lambda a:ground(a)[2])
    if 'two candidates' in text:
        return min(opts,key=lambda a:ground(a)[0]*(1 if 'left' in text else -1))
    if 'flat image' in text or 'hidden behind' in text:
        return min(opts,key=lambda a:dist(ground(a)[:2],ground(refs[0])[:2]))
    if 'appears' in text:
        return min(opts,key=lambda a:ground(a)[int('higher' in text)])
    return min(opts,key=lambda a:ground(a)[2]*(-1 if 'farther' in text or 'farthest' in text else 1))
