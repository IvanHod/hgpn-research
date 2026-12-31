"""Reuse each image and each bank for the crossed pair assignment experiment."""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .axis_probe import layouts, adapt, s
from .rank_probe import read, probe
from .rank_radius import pairs, radial, connected
from .transfer import bank
from .tiles import split
from .run import out


def differences(v,y):
    # panel x pair x member x coordinate. First member is arc iff y=+1.
    i,j = np.indices(y.shape)
    a = (y>0).astype(int)
    corner = v[i,j,a]
    arc = v[i,j,1-a]
    return np.stack([y[...,None]*(other-corner) for other in (arc,arc[:,np.arange(128)^1])])


def margins(v,y):
    d = differences(v,y)
    scores = []
    for train in d:
        pred = probe(train[0],y[0],d[:,1:].reshape(-1,v.shape[-1]))
        scores.append(pred.reshape(2,-1,128)*y[1:])
    return np.stack(scores)


def run(row,x,y):
    t = process_time()
    layers,initial = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    variants = list(layouts(layers[1],p[2]))
    _,g,jac = next(layouts(layers[1],initial[2]))
    variants.append(('initial',g,jac))
    # Keep the learned step when replacing the initial template. Constant
    # offsets cancel in every paired difference.
    values = {}
    for a in np.split(x.reshape(-1,14,14),len(x)*8):
        b = bank(layers,p,split(a))
        op = s.project(b,np.eye(49))[0]
        for k,g,j in variants:
            values.setdefault(k,[]).append(adapt(op,g,j,p))
    return {k:margins(np.concatenate(v).reshape(len(x),128,2,-1),y)
            for k,v in values.items()},process_time()-t


def main(stage):
    base = {'first':174011,'repeat':174031,'reverse':174051}[stage]
    rows = read('visible_geo_unit')['runs']
    raw,rank,y = map(np.stack,zip(*(pairs(i,include_raw=True,match_raw=stage=='reverse') for i in range(base,base+7))))
    result = dict(ids=np.arange(base,base+7),seeds=[r['seed'] for r in rows],y=y)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,x in [('raw',raw),('rank',rank)]:
            assert len({a.tobytes() for a in x.reshape(-1,196)})==x.size//196
            jobs = [pool.submit(run,row,x,y) for row in rows]
            runs,times = zip(*(job.result() for job in jobs))
            for k in runs[0]:
                result[name+'_'+k] = np.stack([r[k] for r in runs])
            result[name+'_cpu'] = times
            result[name+'_pixel'] = margins(x.reshape(len(x),128,2,-1),y)
            result[name+'_connected'] = connected(x).mean()
            for key,v in [('radius',radial(x)),('mass',x.sum((-2,-1)))]:
                result[name+'_'+key] = differences(v[...,None],y)[:,:,:,0]*y
            print(name,sum(times), (result[name+'_original']>0).mean((0,3,4)),flush=True)
    np.savez_compressed(out/('factor_'+stage+'.npz'),**result)


if __name__=='__main__':
    main(sys.argv[1])
