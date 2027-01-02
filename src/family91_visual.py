"""Paired 5x5 fields, readout interventions and common gallery indices."""
from itertools import combinations
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from .family91 import STUDY, DIMS, evaluate, grid, setup
from .night87_audit import diagnostics, views, cosine
from .night87_gallery import choose, render

NAMES = dict(ring='ring+',polar='Полярная',beta='Полярная + βr',gabor='Габор',
             free='Габор · центр XY',ellipse='Эллипс · центр XY')


def radial(h):
    # Projection onto functions of radius on the input lattice, excluding DC.
    axis = np.arange(-2,3)**2
    radii = np.add.outer(axis,axis).ravel()
    h = h-h.mean(-1,keepdims=True)
    energy = sum(h[...,radii==r].mean(-1)**2*(radii==r).sum() for r in np.unique(radii))
    return energy/np.maximum((h*h).sum(-1),1e-24)


def audit(rows,ds):
    docs,match = [],[]
    banks = {}
    x,_,_ = ds
    for r in rows:
        doc,sig,_ = diagnostics(r,ds,evaluate)
        mode,seed,w = r['mode'],r['seed'],r['w']
        banks[mode,w,seed] = sig
        layer,p,_,q,_ = evaluate(r,x[:1])
        h = layer.fields(q[0])[0]
        base = layer.fields(p[0])[0]
        for i,slot in enumerate(doc['slots']):
            slot.update(radial_base=radial(base[i]),radial=radial(h[:,i]).mean(),
                        base_cos=cosine(h[:,i],np.broadcast_to(base[i],h[:,i].shape)))
            if mode=='ring':
                alt = setup('gabor',w,seed)[0]
                slot['radial_other_env'] = radial(alt.fields(q[0,:,i:i+1])[0]).mean()
        docs.append(doc)
    for k in DIMS:
        for w in (2,4):
            for a,b in combinations([v for (m,n,_),v in banks.items() if (m,n)==(k,w)],2):
                c = np.abs([[cosine(u,v) for v in b] for u in a])
                match.append(dict(mode=k,w=w,index=c.diagonal().mean(),
                                  optimal=c[linear_sum_assignment(-c)].mean()))
    return docs,match


def gallery(rows,ds,seed,study=STUDY):
    x,ok,y = ds
    x = x[:2]
    rows = [r for r in rows if r['seed']==seed]
    preds = [evaluate(r,x)[2][0].argmax(1) for r in rows]
    ids = [choose(ok[1]&(y==c),preds,c) for c in range(4)]
    ix = np.ravel(ids)
    result = []
    for mode in DIMS:
        models = {}
        for row in rows:
            if row['mode']!=mode:
                continue
            aug = row['aug']
            data = []
            for initial in (True,False):
                layer,p,z,q,_ = evaluate(row,x[:,ix],initial)
                grid(layer,n=72)
                h = layer.fields(q)[0]
                data.append((layer.fields(p[0])[0],
                    {(k,i):h[k,j] for k in range(2) for j,i in enumerate(ix)},
                    {(k,i):int(z[k,j].argmax()) for k in range(2) for j,i in enumerate(ix)}))
            models[mode,aug,row['w']] = data
        for aug in (0,1):
            for c,indices in enumerate(ids):
                name = render(seed,mode,aug,c,indices,x,models,study.root,NAMES[mode])
                result.append(dict(file=name,seed=seed,mode=mode,aug=aug,truth=c,ids=indices,
                    predictions={str(w):[[models[mode,aug,w][b][2][r,i] for b,r in
                        [(0,0),(1,0),(1,1)]] for i in indices] for w in (2,4)}))
    return result


def visual(indices,study=STUDY):
    for i in indices:
        seed = study.starts[i]
        ds = views(seed,study)
        groups = [study.read(f'runs_{i}_{a}.json') for a in (0,1)]
        for a,rows in enumerate(groups):
            docs,match = audit(rows,ds)
            study.write(f'audit_{i}_{a}.json',dict(models=docs,matching=match))
        study.write(f'examples_{i}.json',gallery(sum(groups,[]),ds,seed,study))


if __name__=='__main__':
    visual(map(int,sys.argv[1:]))
