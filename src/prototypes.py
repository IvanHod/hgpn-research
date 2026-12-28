"""OPENBLAS_NUM_THREADS=1 python -m src.prototypes prototypes [or prototypes_check]"""
import sys
from time import process_time
import numpy as np
from . import compare, hierarchy
from .hierarchy_inference import compile_forward
from .run import fit, save

CASES = {'prototypes': (52000,(11,22,33)), 'prototypes_check': (53000,(44,55,66))}


def means(x,y):
    if not np.array_equal(np.unique(y),np.arange(4)):
        raise ValueError('expected four classes')
    return np.stack([x[y==k].mean(0).ravel() for k in range(4)])


def affine(m):
    w,b = 2*m.T,-(m*m).sum(1)
    return lambda x: x.reshape(len(x),-1)@w+b


def verify(x,m,fn):
    a = x.reshape(len(x),-1)
    d = ((a[:,None,:]-m)**2).sum(2)
    z = fn(x)
    np.testing.assert_array_equal(d.argmin(1),z.argmax(1))
    err = abs(z-(a*a).sum(1,keepdims=True)+d).max()
    assert err < 1e-10
    return float(err)


def prototype(ds,images,safe):
    t = process_time()
    for _ in range(30):
        m = means(*ds['train'])
        fn = affine(m)
    elapsed = (process_time()-t)/30
    error = max(verify(x,m,fn) for x,_ in images.values())
    r = dict(history=[],epoch=None,train_cpu_s=elapsed)
    row = compare.evaluate('mean',None,[m],fn,r,images,safe)
    return dict(row,centers=m.tolist(),max_error=error)


def trained(kind,seed,ds,images,safe,diagnose=None,transform=None):
    if kind=='h1':
        layer,p = hierarchy.setup(1,seed)
        model = hierarchy
    else:
        layer,p = kind,compare.init(kind,seed)
        model = compare
    def objective(layer,p,x,y):
        return model.backward(layer,p,transform(x) if transform is not None else x,y)
    q,r = fit(layer,seed,ds,initial=p,objective=objective,predict=model.forward,
              shuffle_seed=17001,epochs=80,lr=.025)
    fn = compile_forward(layer,q) if kind=='h1' else lambda x: model.forward(layer,q,x)[0]
    row = compare.evaluate(kind,seed,q,fn,r,images,safe)
    if diagnose is not None:
        row["geometry"] = diagnose(fn)
    return row


def main(tag):
    base,seeds = CASES[tag]
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    rows = [prototype(ds,images,safe)]
    rows.extend(trained(k,s,ds,images,safe) for k in ('linear','h1') for s in seeds)
    print(tag,safe.sum(),rows[0]['max_error'])
    for k in ('mean','linear','h1'):
        g = [r for r in rows if r['kind']==k]
        a = 100*np.array([[r['full']['acc'],r['base']['acc'],np.mean([r[d]['acc'] for d in
                          ('left','right','up','down')])] for r in g])
        cm = np.sum([r['full']['cm'] for r in g],0)
        print(k,a.mean(0).round(3),a.std(0,ddof=1).round(2) if len(g)>1 else None,
              np.mean([[r['ce'],r['train_cpu_s'],r['us']] for r in g],0).round(6),
              cm.tolist(),cm[1,2]+cm[2,1])
        if len(g)>1:
            h = np.array([r['history'] for r in g])
            print(h[:,[0,79],2].mean(0).round(3),h[:,:,4].max(),[r['epoch'] for r in g])
    save(tag+'.json',dict(splits=splits,safe=int(safe.sum()),shuffle=17001,runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
