"""Compare G(x) and shifted G(x+d) analytically, on common pixel centers."""
from time import process_time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import linear_sum_assignment
from .model import rate
from .shift85 import MOVES, groups, grid, setup, forward, load, save


def rms(x):
    return np.sqrt(np.mean(x*x))


def match(a,b):
    cost = np.mean((a[:,:,None,:]-b[:,None,:,:])**2,-1)
    diag = np.diagonal(cost,axis1=1,axis2=2).mean(1)
    best = [c[linear_sum_assignment(c)].mean() for c in cost]
    return np.column_stack((diag,best))


def approx(x,h):
    u,d,v = np.linalg.svd(h,full_matrices=False)
    alpha = (v@x[...,None])[...,0]
    def error(scale):
        pred = ((alpha*scale)[:,None,:]@v)[:,0]
        return ((x-pred)**2).mean(1)
    return np.stack([error(d>1e-10*d[:,:1]),error(d*d/(d*d+.001)),
                     ((x-h.sum(1))**2).mean(1)],1)


def inverse(layer,p,q,x):
    a = rate(layer,p[1])[...,None]*layer.fields(p[0])[1]
    out = {}
    for name,start in [('raw',0),('shape',2)]:
        m = a[:,start:].reshape(-1,25)
        d = np.linalg.svd(m,compute_uv=False)
        rank = int((d>d[0]*1e-10).sum())
        out[name] = dict(rank=rank,condition=d[0]/d[-1])
        if rank == 25:
            rhs = q[...,start:]
            if start:
                f = layer.features(q)[...,2:].copy()
                f[...,1] = (f[...,1]-.05)/.95
                rhs = np.log(f/(1-f))
            y = (rhs-p[0][:,start:]).reshape(-1,len(m))
            t = process_time()
            rec = np.linalg.lstsq(m,y.T,rcond=1e-10)[0].T
            out[name].update(rmse=rms(rec-x),cpu=process_time()-t)
    return out


def run(row, tag="shift85"):
    t = process_time()
    w = row['w']
    _, data = load(row['i'], tag)
    idx = np.concatenate([np.flatnonzero(data['t']==k)[:16] for k in range(4)])
    v,mask = data['v'][:,idx],data['mask'][:,idx]
    layer = grid(setup(w,row['seed'])[0])
    p = list(map(np.asarray,row['weights']))
    x = v.reshape(-1,25)
    q = forward(layer,p,x)[1][0].reshape(len(v),len(idx),w,6)
    f = layer.features(q)
    h = layer.fields(q)[0]
    doc = dict(seed=row['seed'],w=w, inverse=inverse(layer,p,q,x))
    costs = []
    for i,(dx,dy) in enumerate(MOVES):
        a,b = np.meshgrid(np.arange(-2,3)+dx,np.arange(-2,3)+dy)
        keep = ((abs(a)<=2)&(abs(b)<=2)).ravel()
        aligned = grid(layer,dx,dy).fields(q[i])[0]
        ref = h[0][:,:,keep]
        costs.append(np.column_stack([match(ref,h[i][:,:,keep]),match(ref,aligned[:,:,keep])]))
    costs = np.stack(costs)
    grid(layer)
    start = process_time()
    errors = approx(x,h.reshape(-1,w,25)).reshape(len(v),len(idx),3)
    doc['svd_cpu'] = process_time()-start
    fixed = np.broadcast_to(layer.fields(p[0])[0],(len(x),w,25))
    base = approx(x,fixed).reshape(len(v),len(idx),3)
    for key,sl,valid in groups(mask):
        for name,k in [('all',np.ones_like(valid)),('inside',valid)]:
            phase = (q[sl,...,1]-q[0,...,1])[k]
            amp = np.linalg.norm(f[sl,...,:2],axis=-1)-np.linalg.norm(f[0,...,:2],axis=-1)
            doc[name+key] = dict(n=int(k.sum()),phase=rms(np.angle(np.exp(1j*phase))),
                amp=rms(amp[k]),shape=np.sqrt(np.mean((f[sl,...,2:]-f[0,...,2:])[k]**2,(0,1))).tolist(),
                fields=np.sqrt(costs[sl][k].mean(0)).tolist(),
                approx=np.sqrt(errors[sl][k].mean(0)).tolist(),
                fixed_ls=np.sqrt(base[sl][k].mean(0)[0]))
    doc['cpu'] = process_time()-t
    return doc


if __name__ == '__main__':
    with ProcessPoolExecutor(3) as pool:
        save('shift85_fields.json',dict(rows=list(pool.map(run,load(0)[0]+load(1)[0]))))
