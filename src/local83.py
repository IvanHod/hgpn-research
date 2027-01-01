"""Frozen first-layer probes, CPU only. No labels enter the harmonic bank."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import sys
import numpy as np
from .local82_probe import seams,curves,extract,setup,read,out,save
from .model import rate


def rows(series):
    return [r for stage in ('start','wide') for r in read('local82_'+stage)['rows']
            if r['base']==182011+40*series]


def kernels(x,y,test):
    """Unpenalized intercept, including centering the polynomial feature map."""
    center = x.mean(0)
    a = x-center
    scale = np.mean((a*a).sum(1))
    gram = a@a.T/max(scale,1e-14)
    cross = (test-center)@a.T/max(scale,1e-14)
    predictions = []
    for g,h in [(gram,cross),(2*gram+gram**2,2*cross+cross**2)]:
        col = g.mean(0)
        def centered(v):
            return v-v.mean(1,keepdims=True)-col+col.mean()
        g = centered(g)
        alpha = .01*max(np.trace(g)/len(x),1e-12)
        beta = np.linalg.solve(g+alpha*np.eye(len(x)),y-y.mean(0))
        predictions.append(centered(h)@beta+y.mean(0))
    return np.stack(predictions)


def jacobian(layer,p,x):
    a = rate(layer,p[1])[...,None]*layer.fields(p[0])[1]
    q = p[0]+np.einsum('bp,idp->bid',x,a)
    j = layer.fields(q)[1]
    return a,np.einsum('bidp,idk->bipk',j,a).reshape(len(x),-1,49)


def spectrum(a):
    d = np.linalg.svd(a,compute_uv=False)
    return dict(rank=(d>1e-10*d[...,:1]).sum(-1).tolist(),
                ratio=(d[...,-1]/d[...,0]).tolist())


def task(row):
    t = process_time()
    base = row['base']+1000
    w = row['width']
    layer,_ = setup(w,row['seed'])
    p = list(map(np.asarray,row['weights']))
    random = np.random.default_rng(row['seed']+7000).normal(size=(49,6*w))/7
    blocks = [seams(base+i,m) for m in (False,True) for i in (0,1)]
    x,y,g,e = map(np.concatenate,zip(*blocks))
    np.testing.assert_array_equal(e[:1024],e[1024:])
    np.testing.assert_array_equal(y[:1024],y[1024:])
    assert not set(map(bytes,x[:512])).intersection(map(bytes,x[512:1024]))
    a,j = jacobian(layer,p,np.vstack([np.zeros((1,49)),x[1536+np.arange(32)*4+np.arange(32)//8]]))
    doc = dict(seed=row['seed'],base=base,width=w,raw=spectrum(a.reshape(-1,49)),
               no_phase=spectrum(a[:,[0,2,3,4,5]].reshape(-1,49)),
               shape=spectrum(a[:,2:].reshape(-1,49)),fields=spectrum(j))
    v,d = extract(layer,p,x,random)
    doc['min_span_rank'] = int((d>1e-10*d[:,:1]).sum(1).min())
    v['edge'] = e
    v['shape'] = v['physical'].reshape(len(x),w,6)[:,:,2:].reshape(len(x),-1)
    v['no_phase'] = v['raw'].reshape(len(x),w,6)[:,:,[0,2,3,4,5]].reshape(len(x),-1)
    result = {}
    group = np.arange(len(x))//512
    for k,b in v.items():
        errs = []
        for source,target in [(0,1),(0,3),(2,3)]:
            pred = np.zeros((2,*y.shape))
            for i in range(4):
                tr,te = (g==i)&(group==source),(g==i)&(group==target)
                pred[:,te] = kernels(b[tr],y[tr],b[te])
            errs.append((pred-y)[:,group==target])
        result['seam_'+k] = np.stack(errs)
    del v
    x,y = map(np.concatenate,zip(curves(base+2,512),curves(base+3,256),curves(base+3,256,.5)))
    v,_ = extract(layer,p,x,random)
    for k,b in v.items():
        pred = kernels(b[:512],y[:512],b[512:])
        result['curve_'+k] = (pred-y[512:]).reshape(2,2,256,5).swapaxes(0,1)
    doc['cpu'] = process_time()-t
    assert all(np.isfinite(a).all() for a in result.values())
    return doc,result


def main(series):
    with ProcessPoolExecutor(max_workers=3) as pool:
        docs,values = zip(*pool.map(task,rows(series)))
    for doc in docs[::3]:
        print(doc['width'],doc['shape']['rank'],min(doc['fields']['rank']))
    save(f'local83_{series}.json',dict(rows=docs))
    np.savez_compressed(out/f'local83_{series}.npz',**{k:np.stack([r[k] for r in values]) for k in values[0]})


if __name__=='__main__':
    main(int(sys.argv[1]))
