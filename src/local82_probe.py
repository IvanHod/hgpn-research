"""Probe raw coordinates, physical parameters, fields and subspaces on the same tiles."""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .local82_train import setup,save,forward
from .local82_data import curves,seams
from .dual_run import pack,read,out
from .edge_decode import decode


def encode(layer,p,x,random):
    _,(q,_,physical) = forward(layer,p,x)
    h = layer.fields(q)[0]
    b = (h/np.sqrt(1e-4+(h*h).sum(-1,keepdims=True))).swapaxes(-1,-2)
    u,d,_ = np.linalg.svd(b,full_matrices=False)
    keep = d>1e-10*d[:,:1]
    def operator(gain):
        return pack((u*gain[:,None,:])@u.swapaxes(-1,-2))
    return dict(pixel=x,random=x@random,raw=q.reshape(len(x),-1),physical=physical,
                fields=h.reshape(len(x),-1),span=operator(keep),
                ridge=operator(d*d/(d*d+.1))),d


def extract(layer,p,x,random):
    parts,d = [],[]
    for start in range(0,len(x),64):
        a,b = encode(layer,p,x[start:start+64],random)
        parts.append(a)
        d.append(b)
    return {k:np.concatenate([r[k] for r in parts]) for k in parts[0]},np.concatenate(d)


def calibration(row,offset=0):
    t = process_time()
    w,seed,base = row['width'],row['seed'],row['base']
    base += offset
    layer,_ = setup(w,seed,row['kind'])
    p = list(map(np.asarray,row['weights']))
    random = np.random.default_rng(seed+7000).normal(size=(49,6*w))/7
    parts = [seams(base+i,m) for m in (False,True) for i in (10,11)]
    x,y,g,e = map(np.concatenate,zip(*parts))
    np.testing.assert_array_equal(e[:1024],e[1024:])
    np.testing.assert_array_equal(y[:1024],y[1024:])
    v,d = extract(layer,p,x,random)
    v['edge'] = e
    doc = dict(seed=seed,width=w,base=base,kind=row['kind'])
    energy = d**2
    doc.update(min_rank=int((d>1e-10*d[:,:1]).sum(-1).min()),
               condition=np.quantile(d[:,0]/d[:,-1],[.5,.99]).tolist(),
               effective_rank=np.mean(energy.sum(1)**2/(energy**2).sum(1)))
    raw = {}
    group = np.arange(len(x))//512
    for k,a in v.items():
        errs = []
        for train,test in ((0,1),(0,3),(2,3)):
            pred = np.zeros_like(y)
            for side in range(4):
                i,j = (group==train)&(g==side),(group==test)&(g==side)
                pred[j] = decode(a[i],y[i],a[j])
            errs.append((pred-y)[group==test])
        raw['seam_'+k] = np.stack(errs)
    del v
    parts = [curves(base+20,512),curves(base+21,256),curves(base+21,256,.5)]
    x,y = map(np.concatenate,zip(*parts))
    noise = np.random.default_rng(base+22).uniform(0,.02,(64,49))
    v,_ = extract(layer,p,np.vstack([x,np.zeros((1,49)),noise]),random)
    doc['background'] = {}
    for k,a in v.items():
        pred = decode(a[:512],y[:512],a[512:1024])
        raw['curve_'+k] = (pred-y[512:]).reshape(2,256,5)
        signal = np.linalg.norm(a[:512]-a[1024],axis=1).mean()
        doc['background'][k] = dict(zero_norm=np.linalg.norm(a[1024]),
            relative_noise=np.linalg.norm(a[1025:]-a[1024],axis=1).mean()/signal)
    doc['cpu'] = process_time()-t
    assert all(np.isfinite(a).all() for a in raw.values())
    return doc,raw


def main(stage):
    rows = read('local82_'+stage)['rows']
    with ProcessPoolExecutor(max_workers=3) as pool:
        docs,values = zip(*pool.map(calibration,rows))
    save('local82_'+stage+'_probe.json',dict(rows=docs))
    np.savez_compressed(out/f'local82_{stage}.npz',**{k:np.stack([r[k] for r in values]) for k in values[0]})


if __name__=='__main__':
    main(sys.argv[1])
