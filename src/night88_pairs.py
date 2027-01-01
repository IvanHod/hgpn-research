"""Within-pair ranking of arcs vs angles without fitting or threshold selection."""
import numpy as np
from .night88 import STUDY
from .night87_audit import evaluate
from .shift85_heads import inputs,net
from .shapes import sample
from .shift85 import raster

SEEDS = (188111,188151)
MOVES = [(0,0),(.5,0),(-.5,0),(0,.5),(0,-.5)]


def pairs(seed):
    rows = sample(64,seed)
    n = len(rows)
    rows = np.repeat(rows,2,axis=0)
    rows[:,0] = np.tile([1,2],n)
    xs,ok = map(np.stack,zip(*(raster(rows,m) for m in MOVES)))
    x = xs.reshape(5,n,2,25)
    valid = ok.reshape(5,n,2).all(2)
    valid &= valid[0]
    change = np.linalg.norm(x-x[0],axis=-1)
    similar = np.abs(change[:,:,0]-change[:,:,1]) <= .1*change.mean(2)
    return x,valid,similar,change


def logits(row,x):
    w = row['w']
    if row['mode'] in ('cnn','linear'):
        return net(list(map(np.asarray,row['weights'])),
                   inputs(x.reshape(-1,25),row['mode'])).reshape(*x.shape[:-1],4),None
    _,p,z,_,f = evaluate(row,x.reshape(len(x),-1,25))
    coeff = (p[2][:,2]-p[2][:,1]).reshape(w,6)
    contributions = (f.reshape(*x.shape[:-1],w,6)*coeff).sum(-1)
    z = z.reshape(*x.shape[:-1],4)
    np.testing.assert_allclose(contributions.sum(-1)+p[3][2]-p[3][1],z[...,2]-z[...,1],atol=1e-12)
    return z,contributions


def rank_score(d):
    return (d>0).astype(float)+.5*(d==0)


def measure(z,h,keep):
    a = z[keep]
    d = a[...,2]-a[...,1]
    gap = d[:,1]-d[:,0]
    pred = a.argmax(-1)
    score = rank_score(gap)
    result = dict(n=len(a),rank=score.mean(),gap=gap.mean(),
                  binary=((d[:,0]<0).mean()+(d[:,1]>0).mean())/2,
                  arc_preference=(d>0).mean(),both=(pred==[1,2]).all(1).mean(),
                  counts=[np.bincount(pred[:,i],minlength=4).tolist() for i in (0,1)])
    if h is not None:
        part = h[keep][:,1]-h[keep][:,0]
        result.update(mean_part=part.mean(0).tolist(),
                      drop=(score[:,None]-rank_score(gap[:,None]-part)).mean(0).tolist())
    return result


def run(row,panels):
    out = {k:row[k] for k in ('mode','seed','w','aug')}
    out['panels'] = []
    for x,valid,similar,change in panels:
        z,h = logits(row,x)
        masks = dict(original=valid[:1],shift=valid[1:],matched=valid[1:]&similar[1:])
        stats = {}
        for key,m in masks.items():
            sl = slice(0,1) if key=='original' else slice(1,None)
            stats[key] = measure(z[sl],None if h is None else h[sl],m)
            stats[key]['input_change'] = change[sl][m].mean(0).tolist()
            if key!='original':
                stats[key]['before'] = measure(np.broadcast_to(z[0],z[1:].shape),None,m)
        out['panels'].append(stats)
    return out


if __name__=='__main__':
    panels = [pairs(seed) for seed in SEEDS]
    for mode in ('parallel','controls','sequential'):
        rows = [r for j in (0,1) for r in STUDY.read(f'{mode}_{j}.json')]
        STUDY.write(f'pairs_{mode}.json',[run(r,panels) for r in rows])
