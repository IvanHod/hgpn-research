"""OPENBLAS_NUM_THREADS=1 python -m src.batches batches [or batches_check]"""
import json
import sys
from time import process_time
import numpy as np
from .quota import (half, margin, predict, orbit, KINDS, trained, compare, save,
                    out, sample, render, inside, ce)
from .adaptive import gated

CASES = {'batches':(72000,(11,22,33)), 'batches_check':(73000,(44,55,66))}
SIZES = (8,32,100)


def partitions(order,size,labels=None):
    groups = [order] if labels is None else [order[labels[order]==i] for i in np.unique(labels)]
    return [g[j:j+size] for g in groups for j in range(0,len(g),size)]


def select(gap,parts):
    mask = np.zeros(len(gap),bool)
    for ix in parts:
        mask[ix[np.argsort(gap[ix],kind='stable')[:len(ix)//2]]] = True
    return mask


def timing(run,x,parts,expected):
    batches = [x[ix] for ix in parts]
    times = []
    for _ in range(3):
        t = process_time()
        outputs = [run(b) for b in batches]
        times.append((process_time()-t)*1e6/len(x))
    np.testing.assert_allclose(np.vstack(outputs),expected[np.concatenate(parts)],atol=1e-10,rtol=0)
    return float(np.median(times))


def study(fn,x,y,labels,t,seed):
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(y)) for _ in range(12)]
    z = orbit(fn,x)
    pair,full = z[:2].mean(0),z.mean(0)
    gap = margin(pair)
    rows = []
    for size in SIZES:
        for mode in ('gate','four','random','grouped'):
            groups = labels if mode=='grouped' else None
            first = partitions(orders[0],size,groups)
            if mode=='gate':
                masks = (gap<t)[None,:]
                run = lambda b:gated(fn,b,t)
            elif mode=='four':
                masks = np.ones((1,len(y)),bool)
                run = lambda b:predict(fn,b,(0,1,2,3))
            else:
                masks = np.stack([select(gap,partitions(o,size,groups)) for o in orders])
                assert (masks.sum(1)<=len(y)//2).all()
                run = lambda b:half(fn,b)
            scores = np.where(masks[:,:,None],full,pair)
            pred = scores.argmax(2)
            cm = np.mean([np.bincount(y*4+p,minlength=16).reshape(4,4) for p in pred],0)
            rows.append(dict(size=size,mode=mode,acc=(pred==y).mean(),
                             acc_by_order=(pred==y).mean(1).tolist(),cm=cm.tolist(),
                             ce=np.mean([ce(a,y) for a in scores]),passes=2+2*masks.mean(),
                             reroute=(masks!=masks[0]).any(0).mean(),
                             change=(pred!=pred[0]).any(0).mean(),
                             us=timing(run,x,first,scores[0])))
    return rows


def main(tag):
    base,seeds = CASES[tag]
    thresholds = json.loads((out/'adaptive.json').read_text())['thresholds']
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    x,y = images['base']
    raw = sample(300,base+4)
    wide = raw[raw[:,0]==1]
    wide[:,7] = 1.
    wide[:,1] = np.deg2rad(12)
    wide[:,2:4] = [-.75/7,0]
    wide = wide[[inside(r) for r in wide]]
    rendered = render(wide,14)
    panel = np.concatenate([np.rot90(rendered,-k,axes=(1,2)) for k in range(4)])
    orientation = np.repeat(np.arange(4),len(wide))
    print(tag,len(wide),flush=True)
    rows = []
    for k in KINDS:
        def diagnose(fn):
            return dict(test=study(fn,x,y,y,thresholds[k],base+5),
                        wide=study(fn,panel,np.ones(len(panel),int),orientation,thresholds[k],base+6))
        g = [trained(k,s,ds,images,safe,diagnose) for s in seeds]
        rows.extend(g)
        h = np.array([r['history'] for r in g])
        print(k,h[:,[0,79],2].mean(0).round(3),round(h[:,:,4].max(),2),
              round(np.mean([r['train_cpu_s'] for r in g]),3),flush=True)
        for name in ('test','wide'):
            for group in zip(*(r['geometry'][name] for r in g)):
                if k!='h1' and group[0]['size']!=100:
                    continue
                a = np.array([r['acc']*100 for r in group])
                print(name,group[0]['size'],group[0]['mode'],a.mean().round(3),a.std(ddof=1).round(2),
                      np.mean([[r['us'],r['passes'],100*r['reroute'],100*r['change'],
                                100*r['cm'][1][0]/sum(r['cm'][1])] for r in group],0).round(3))
    save(tag+'.json',dict(splits=splits,shuffle=17001,order_seeds=[base+5,base+6],
                          wide_seed=base+4,wide_n=len(wide),thresholds=thresholds,runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
