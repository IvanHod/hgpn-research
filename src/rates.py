"""OPENBLAS_NUM_THREADS=1 python -m src.rates rates [or rates_check]"""
import sys
import numpy as np
from . import compare, hierarchy
from .hierarchy_inference import compile_forward
from .run import fit, save

CASES = {'rates': (49000,(11,22,33)), 'rates_check': (50000,(44,55,66))}
KINDS = ('mlp2','cnn','h1')
RATES = (.025,.005)


def activity(x,p):
    return (compare.forward('mlp2',p,x)[1][1]>0).sum(0).tolist()


def choose(records):
    return min(records,key=lambda r:r['history'][r['epoch']-1][2])


def pair(kind,seed,ds,images,safe):
    if kind=='h1':
        layer,p = hierarchy.setup(1,seed)
        model = hierarchy
    else:
        layer,p = kind,compare.init(kind,seed)
        model = compare
    records = []
    for lr in RATES:
        path = [] if kind=='mlp2' else None
        q,r = fit(layer,seed,ds,initial=p,objective=model.backward,predict=model.forward,
                  shuffle_seed=17001,epochs=80,snapshots=path,lr=lr)
        if path is not None:
            r['active'] = [activity(ds['train'][0],w) for w in [p]+path]
            assert r['active'][r['epoch']]==activity(ds['train'][0],q)
        r.update(lr=lr,weights=q)
        records.append(r)
    winner = choose(records)
    for r in records:
        q = r.pop('weights')
        fn = compile_forward(layer,q) if kind=='h1' else lambda x: model.forward(layer,q,x)[0]
        x,y = ds['val']
        z = fn(x)
        ce = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
        np.testing.assert_allclose(ce,r['history'][r['epoch']-1][2],atol=1e-10,rtol=0)
        row = compare.evaluate(kind,seed,q,fn,r,images,safe)
        if 'active' in r:
            row['active'] = r['active']
        yield dict(row,lr=r['lr'],selected=r is winner)


def report(rows):
    for k in KINDS:
        for rate in (*RATES,None):
            g = [r for r in rows if r['kind']==k and
                 (r['selected'] if rate is None else r['lr']==rate)]
            a = 100*np.array([[r['full']['acc'],np.mean([r[d]['acc'] for d in
                             ('left','right','down','up')])] for r in g])
            cm = np.sum([r['full']['cm'] for r in g],0)
            h = np.array([r['history'] for r in g])
            print(k,rate,a.mean(0).round(3),a.std(0,ddof=1).round(2),
                  np.mean([[r['ce'],r['train_cpu_s'],r['us']] for r in g],0).round(3),
                  cm.sum(1)-cm.diagonal(),cm[1,2]+cm[2,1],round(h[:,:,4].max(),2),
                  h[:,[0,79],2].mean(0).round(3),[r['epoch'] for r in g],
                  [r['lr'] for r in g if r['selected']])
            if k=='mlp2' and rate:
                print([(r['active'][0],r['active'][r['epoch']],r['full']['acc']) for r in g])


def main(tag):
    base,seeds = CASES[tag]
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    rows = [r for k in KINDS for seed in seeds for r in pair(k,seed,ds,images,safe)]
    print(tag,safe.sum())
    report(rows)
    save(tag+'.json',dict(splits=splits,shuffle=17001,runs=rows,safe=int(safe.sum())))


if __name__=='__main__':
    main(sys.argv[1])
