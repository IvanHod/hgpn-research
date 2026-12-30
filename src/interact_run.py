"""OPENBLAS_NUM_THREADS=1 python -m src.interact_run direct [or direct_check]"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import interactions as m, compare
from .run import fit, save

CASES = {'direct':(74000,(11,22,33)), 'direct_check':(75000,(44,55,66))}


def frozen_gain(layers,p,x,y):
    loss,grads = m.backward(layers,p,x,y)
    grads[5] = np.zeros_like(p[5])
    return loss,grads


def train(seed,w,o,mode,ds):
    layers,p = m.setup(seed,w,o,mode)
    objective = frozen_gain if mode in ('fixedrole','fixedmap','halfrole') else m.backward
    q,r = fit(layers,seed,ds,initial=p,objective=objective,predict=m.forward,
              shuffle_seed=17001,epochs=40,lr=.025)
    return seed,w,o,mode,q,r


def probe(layers,p,x):
    logits,(_,z,_,cache) = m.forward(layers,p,x)
    r,params = cache[2],cache[4]
    def change(v,keep=None,params=params):
        corr = m.aggregate(v,params,keep,unit=layers[1].unit,radial=layers[1].radial,spread=layers[1].spread,special=layers[1].index_special,local_mass=layers[1].local_mass,gain=p[5] if layers[1].gain_mode else None,bias=m.score_bias(layers,p))[0]
        u = p[2]+1.2*m.sigmoid(p[3])*corr
        pred = layers[1].features(u).reshape(len(x),-1)@p[-2]+p[-1]
        return [np.sqrt(((u-z)**2).mean()),(pred.argmax(1)!=logits.argmax(1)).mean()]
    n = 4*r.shape[2]
    removal = [change(r,np.arange(n)!=i) for i in range(n)]
    rev = params
    if layers[1].intrinsic:
        beta,q = params
        rev = (beta,q.reshape(len(x),4,-1,q.shape[-1])[:,:,::-1].reshape(q.shape))
    return dict(reverse=change(r[:,:,::-1],params=rev),removal=removal)


def main(tag,grid=None):
    base,seeds = CASES[tag]
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    rows = []
    print(tag,safe.sum(),flush=True)
    if grid is None:
        grid = [(w,0 if mode=='single' else 8,mode) for w in (4,8)
                for mode in ('single','mean','set','ordered')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for w,o,mode in grid:
            jobs = [pool.submit(train,s,w,o,mode,ds) for s in seeds]
            g = []
            for job in jobs:
                seed,_,_,_,p,r = job.result()
                layers = m.setup(seed,w,o,mode)[0]
                def fn(x):
                    return m.forward(layers,p,x)[0]
                row = compare.evaluate(mode,seed,p,fn,r,images,safe)
                if mode in ('fixedrole','fixedmap','halfrole'):
                    np.testing.assert_array_equal(p[5],m.setup(seed,w,o,mode)[1][5])
                    row['fixed'] = p[5].size
                    row['params'] -= row['fixed']
                row.update(width=w,outputs=o,weights=[v.tolist() for v in p])
                if o:
                    row.update(probe(layers,p,images['base'][0][:100]))
                g.append(row)
            rows.extend(g)
            a = 100*np.array([[r['full']['acc'],np.mean([r[d]['acc'] for d in
                             ('left','right','up','down')])] for r in g])
            cm = np.sum([r['full']['cm'] for r in g],0)
            print(w,o,mode,g[0]['params'],a.mean(0).round(3),a.std(0,ddof=1).round(2),
                  np.mean([[r['ce'],r['train_cpu_s'],r['us']] for r in g],0).round(4),
                  cm.sum(1)-cm.diagonal(),flush=True)
            save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
