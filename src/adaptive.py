"""OPENBLAS_NUM_THREADS=1 python -m src.adaptive adaptive [or adaptive_check]"""
import sys
import json
from time import process_time
import numpy as np
from .pairs import (ce, predict, rotated_scores, KINDS, trained, compare, save,
                    sample, render, inside, orbit, raster, metrics, out)

CASES = {'adaptive':(68000,(11,22,33)), 'adaptive_check':(69000,(44,55,66))}


def margin(z):
    a = np.sort(z,axis=-1)
    return a[..., -1]-a[..., -2]


def choose(z,y):
    pair = z[:2].mean(0)
    gap = margin(pair)
    candidates = []
    for t in np.unique(np.quantile(gap,np.arange(11)/20)):
        mask = gap<t
        if mask.mean()<=.5:
            scores = np.where(mask[:,None],z.mean(0),pair)
            candidates.append(dict(threshold=float(t),passes=2+2*mask.mean(),ce=ce(scores,y)))
    return min(candidates,key=lambda r:r['ce']),candidates


def gated(fn,x,t):
    pair = predict(fn,x,(0,1))
    mask = margin(pair)<t
    if mask.any():
        part = x[mask]
        pair[mask] = .5*pair[mask]+.25*(fn(raster(part,2))+fn(raster(part,3)))
    return pair


def reference(z,t):
    pair = rotated_scores(z,(0,1))
    mask = margin(pair)<t
    return np.where(mask[...,None],z.mean(0),pair),2+2*mask.mean(axis=1)


def bench(fn,x):
    times = []
    for _ in range(3):
        start = process_time()
        for i in range(0,len(x),100):
            fn(x[i:i+100])
        times.append((process_time()-start)*1e6/len(x))
    return float(np.median(times))


def evaluate(fn,images,safe,wide,t):
    x,y = images['base']
    z = orbit(fn,x)
    w = orbit(fn,wide)
    shifts = {k:orbit(fn,a[safe]) for k,(a,_) in images.items() if k!='base'}
    modes = {}
    for name,limit in [('two',0),('gate',t),('four',np.inf)]:
        def run(a):
            if name=='gate':
                return gated(fn,a,t)
            return predict(fn,a,(0,1) if name=='two' else (0,1,2,3))
        scores,passes = reference(z,limit)
        direct = np.vstack([run(v) for v in np.split(x,8)])
        np.testing.assert_allclose(direct,scores[0],atol=1e-10,rtol=0)
        pred = scores.argmax(2)
        np.testing.assert_array_equal(direct.argmax(1),pred[0])
        preds = reference(w,limit)
        flip = (pred!=pred[0]).any(0)
        row = dict(full=metrics(y,pred[0]),ce=ce(scores[0],y),passes=passes[0],
                   flip=flip.mean(),by_class=[flip[y==i].mean() for i in range(4)],
                   wide=[np.bincount(p,minlength=4).tolist() for p in preds[0].argmax(2)],
                   wide_passes=preds[1].mean(),us=bench(run,x))
        for key,u in shifts.items():
            v,cost = reference(u,limit)
            row[key] = dict(metrics(y[safe],v[0].argmax(1)),passes=cost[0])
        modes[name] = row
    return modes


def main(tag):
    base,seeds = CASES[tag]
    frozen = None if tag=='adaptive' else json.loads((out/'adaptive.json').read_text())['thresholds']
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    raw = sample(300,base+4)
    wide = raw[raw[:,0]==1]
    wide[:,7] = 1.
    wide[:,1] = np.deg2rad(12)
    wide[:,2:4] = [-.75/7,0]
    panel = render(wide[[inside(r) for r in wide]],14)
    vx,vy = ds['val']
    rows,thresholds,grid = [],{},{}
    print(tag,safe.sum(),len(panel))
    for k in KINDS:
        g = [trained(k,s,ds,images,safe,lambda fn:fn) for s in seeds]
        if frozen is None:
            val = np.concatenate([orbit(r['geometry'],vx) for r in g],axis=1)
            best,grid[k] = choose(val,np.tile(vy,len(g)))
            thresholds[k] = best['threshold']
            print(best)
        else:
            thresholds[k] = frozen[k]
        for r in g:
            r['modes'] = evaluate(r.pop('geometry'),images,safe,panel,thresholds[k])
        rows.extend(g)
        h = np.array([r['history'] for r in g])
        print(k,h[:,[0,79],2].mean(0).round(3),round(h[:,:,4].max(),2),
              round(np.mean([r['train_cpu_s'] for r in g]),3))
        for name in ('two','gate','four'):
            group = [r['modes'][name] for r in g]
            dirs = ('left','right','up','down')
            a = 100*np.array([[r['full']['acc'],np.mean([r[d]['acc'] for d in dirs])] for r in group])
            cm = np.sum([r['full']['cm'] for r in group],0)
            print(name,a.mean(0).round(3),a.std(0,ddof=1).round(2),
                  np.mean([[r['ce'],r['us'],100*r['flip'],r['passes'],
                            np.mean([r[d]['passes'] for d in dirs]),r['wide_passes']] for r in group],0).round(4),
                  cm.sum(1)-cm.diagonal(),round(100*np.mean([np.array(r['wide'])[:,0] for r in group])/len(panel),2))
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),wide_seed=base+4,
                          wide_n=len(panel),thresholds=thresholds,grid=grid,runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
