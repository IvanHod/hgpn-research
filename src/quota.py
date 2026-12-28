"""OPENBLAS_NUM_THREADS=1 python -m src.quota quota [or quota_check]"""
import json
import sys
import numpy as np
from .adaptive import (margin, predict, raster, bench, evaluate, orbit, rotated_scores,
                       KINDS, trained, compare, save, out, sample, render, inside, ce, metrics)

CASES = {'quota':(70000,(11,22,33)), 'quota_check':(71000,(44,55,66))}


def half(fn,x):
    pair = predict(fn,x,(0,1))
    ix = np.argsort(margin(pair),kind='stable')[:len(x)//2]
    if len(ix):
        part = x[ix]
        pair[ix] = .5*pair[ix]+.25*(fn(raster(part,2))+fn(raster(part,3)))
    return pair


def reference(z,order):
    pair = rotated_scores(z,(0,1))
    gap = margin(pair)
    mask = np.zeros_like(gap,bool)
    for start in range(0,len(order),100):
        ids = order[start:start+100]
        rank = np.argsort(gap[:,ids],axis=1,kind='stable')
        mask[np.arange(4)[:,None],ids[rank[:,:len(ids)//2]]] = True
    assert np.all(mask.sum(1)==len(order)//2)
    return np.where(mask[...,None],z.mean(0),pair),mask


def both(fn,images,safe,panel,width,t,seed):
    modes = evaluate(fn,images,safe,panel,t)
    x,y = images['base']
    z,w = orbit(fn,x),orbit(fn,panel)
    shifts = {k:orbit(fn,a[safe]) for k,(a,_) in images.items() if k!='base'}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    subset = rng.permutation(safe.sum())
    wide = rng.permutation(len(panel))
    for name,idx,si,wi in [('random',order,subset,wide),
            ('grouped',order[np.argsort(y[order],kind='stable')],
             subset[np.argsort(y[safe][subset],kind='stable')],np.argsort(width))]:
        scores,mask = reference(z,idx)
        pred = scores.argmax(2)
        batch = x[idx]
        direct = np.vstack([half(fn,b) for b in np.split(batch,8)])
        np.testing.assert_allclose(direct,scores[0,idx],atol=1e-10,rtol=0)
        np.testing.assert_array_equal(direct.argmax(1),pred[0,idx])
        wp,wm = reference(w,wi)
        row = dict(full=metrics(y,pred[0]),ce=ce(scores[0],y),passes=2+2*mask[0].mean(),
                   flip=(pred!=pred[0]).any(0).mean(),us=bench(lambda a:half(fn,a),batch),
                   wide=[np.bincount(p,minlength=4).tolist() for p in wp.argmax(2)],
                   wide_passes=2+2*wm.mean(),rates=[mask[0,y==i].mean() for i in range(4)])
        for k,u in shifts.items():
            v,m = reference(u,si)
            row[k] = dict(metrics(y[safe],v[0].argmax(1)),passes=2+2*m[0].mean())
        if name=='random':
            old_pred,old_mask = pred[0],mask[0]
        else:
            row.update(changed=(pred[0]!=old_pred).mean(),rerouted=(mask[0]!=old_mask).mean())
        modes[name] = row
    return modes


def main(tag):
    base,seeds = CASES[tag]
    thresholds = json.loads((out/'adaptive.json').read_text())['thresholds']
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    raw = sample(300,base+4)
    wide = raw[raw[:,0]==1]
    wide[:,7] = 1.
    wide[:,1] = np.deg2rad(12)
    wide[:,2:4] = [-.75/7,0]
    wide = wide[[inside(r) for r in wide]]
    panel = render(wide,14)
    print(tag,safe.sum(),len(panel))
    rows = []
    for k in KINDS:
        def diagnose(fn):
            return both(fn,images,safe,panel,wide[:,5],thresholds[k],base+5)
        g = [trained(k,s,ds,images,safe,diagnose) for s in seeds]
        for r in g:
            r['modes'] = r.pop('geometry')
        rows.extend(g)
        h = np.array([r['history'] for r in g])
        print(k,h[:,[0,79],2].mean(0).round(3),round(h[:,:,4].max(),2),
              round(np.mean([r['train_cpu_s'] for r in g]),3))
        for name in ('two','gate','random','grouped','four'):
            group = [r['modes'][name] for r in g]
            dirs = ('left','right','up','down')
            a = 100*np.array([[r['full']['acc'],np.mean([r[d]['acc'] for d in dirs])] for r in group])
            cm = np.sum([r['full']['cm'] for r in group],0)
            print(name,a.mean(0).round(3),a.std(0,ddof=1).round(2),
                  np.mean([[r['ce'],r['us'],100*r['flip'],r['passes'],
                            np.mean([r[d]['passes'] for d in dirs]),r['wide_passes']] for r in group],0).round(4),
                  cm.sum(1)-cm.diagonal(),round(100*np.mean([np.array(r['wide'])[:,0] for r in group])/len(panel),2))
            if name=='grouped':
                print('change',100*np.mean([[r['changed'],r['rerouted']] for r in group],0))
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),wide_seed=base+4,
                          order_seed=base+5,wide_n=len(panel),thresholds=thresholds,runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
