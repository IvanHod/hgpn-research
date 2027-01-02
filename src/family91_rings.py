"""Annular contrast in the inscribed disk. Keep adapted q fixed."""
import numpy as np
from .family91 import STUDY,evaluate,setup
from .night87_audit import views


def contrast(layer,q):
    radius = np.linspace(0,.7,36)[:,None]
    theta = np.arange(32)*np.pi/16
    layer.x = (radius*np.cos(theta)).ravel()
    layer.y = (radius*np.sin(theta)).ravel()
    layer.r = np.hypot(layer.x,layer.y)
    # Absolute value AFTER angular averaging penalizes arcs of opposite signs.
    h = layer.fields(q)[0].reshape(*q.shape[:-1],36,32)
    profile = np.abs(h.mean(-1))
    return profile.max(-1)-profile[...,0]


if __name__=='__main__':
    out = []
    for i,start in enumerate(STUDY.starts):
        x = views(start,STUDY)[0][:1]
        for a in (0,1):
            for r in STUDY.read(f'runs_{i}_{a}.json'):
                if r['mode']!='ring':
                    continue
                layer,p,_,q,_ = evaluate(r,x)
                other = setup('gabor',r['w'],r['seed'])[0]
                result = dict(seed=r['seed'],w=r['w'],aug=a,base=contrast(layer,p[0]).tolist())
                for name,l in [('ring',layer),('gabor',other)]:
                    values = np.concatenate([contrast(l,b) for b in np.array_split(q[0],20)])
                    result[name] = values.mean(0).tolist()
                out.append(result)
    STUDY.write('rings.json',out)
    for w in (2,4):
        group = [d for d in out if d['w']==w and not d['aug']]
        print(group[0], [np.mean([d[k] for d in group]) for k in ('base','ring','gabor')])
