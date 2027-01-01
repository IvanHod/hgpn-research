"""Frozen physical features vs pixels and valid 3x3 convolution."""
from time import process_time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .shift85 import load, setup, grid, forward, metrics, save


def inputs(x, mode):
    if mode == 'cnn':
        a = np.lib.stride_tricks.sliding_window_view(x.reshape(-1,5,5), (3,3), axis=(1,2))
        return a.reshape(len(x),9,9)
    return x[:,None,:]


def init(x, mode, seed, width=None):
    d = x.shape[-1]
    rng = np.random.default_rng(seed)
    def pair(n,k):
        return [rng.normal(size=(n,k))/np.sqrt(n), np.zeros(k)]
    if mode == 'linear':
        return pair(d,4)
    k = width or (8 if mode == "cnn" else max(4, round(400/(d+5))))
    return pair(d,k)+pair(k*x.shape[1],4)


def net(p,x,y=None):
    if len(p)==4:
        h = np.maximum(x@p[0]+p[1],0)
        a = h.reshape(len(x),-1)
    else:
        a = x[:,0]
    z = a@p[-2]+p[-1]
    if y is None:
        return z
    delta = (np.exp(z-np.logaddexp.reduce(z,1)[:,None])-np.eye(4)[y])/len(x)
    grads = [a.T@delta, delta.sum(0)]
    if len(p)==4:
        g = (delta@p[-2].T).reshape(h.shape)*(h>0)
        grads = [x.reshape(-1,x.shape[-1]).T@g.reshape(-1,g.shape[-1]),g.sum((0,1))]+grads
    return grads


def head(x,y,v,t,mask,mode,seed,width=None,weights=None):
    start = process_time()
    x = inputs(x,mode)
    p = init(x,mode,seed,width)
    rng = np.random.default_rng(seed+100)
    m, s = [[np.zeros_like(b) for b in p] for _ in range(2)]
    step = 0
    for _ in range(20):
        for ix in rng.permutation(len(y)).reshape(-1,100):
            step += 1
            for b,u,r,g in zip(p,m,s,net(p,x[ix],y[ix])):
                u[:] = .9*u+.1*g
                r[:] = .999*r+.001*g*g
                b -= .025*u/(1-.9**step)/(np.sqrt(r/(1-.999**step))+1e-8)
    cpu = process_time()-start
    if weights is not None:
        weights.extend(p)
    z = net(p,inputs(v.reshape(-1,v.shape[-1]),mode)).reshape(len(v),-1,4)
    return dict(cpu=cpu, params=sum(b.size for b in p),
                mac=p[-2].size+(p[0].size*x.shape[1] if len(p)==4 else 0),
                scores=metrics(z,t,mask))


def run(seed, center=False):
    rows, data = load((seed-851)//3)
    x,aug,y,v,t,mask = [data[k] for k in ('x','aug','y','v','t','mask')]
    results = []
    for row in [None]+[r for r in rows if r['seed']==seed]:
        w = row['w'] if row else 0
        if w:
            layer = grid(setup(w,seed)[0])
            p = list(map(np.asarray,row['weights']))
            def encode(u):
                return forward(layer,p,u.reshape(-1,25))[1][-1].reshape(*u.shape[:-1],6*w)
            a,b,c = map(encode,(x,aug,v))
        else:
            a,b,c = x,aug,v
        if center:
            mean = a.mean(0)
            a,b,c = a-mean,b-mean,c-mean
        for mode in (['linear','mlp'] if w else ['linear','mlp','cnn']):
            for j,u in enumerate((a,b)):
                r = head(u,y,c,t,mask,mode,seed)
                r.update(seed=seed,w=w,mode=mode,aug=j)
                results.append(r)
    return results


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        save('shift85_heads.json',dict(rows=sum(pool.map(run,range(851,857)),[])))
        save('shift85_center.json',dict(rows=sum(pool.map(run,range(851,857),[True]*6),[])))
