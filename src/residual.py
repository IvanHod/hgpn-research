"""OPENBLAS_NUM_THREADS=1 python -m src.residual"""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .carriers import start, sample, data, keys, panel, fit, metrics, save
from .model import forward, loss_grad, head_grad, rate, sigmoid

ORDERS = {'parallel':(), 'ascending':(0,1,2,3), 'descending':(3,2,1,0)}


def project(r,h):
    den = (h*h).sum(1,keepdims=True)+1e-8
    scale = (r*h).sum(1,keepdims=True)/den
    return r-scale*h, scale, den


def sequential(layer,p,x,diagnose=False):
    q,u,w,b = p
    alpha = rate(layer,u)
    j = layer.fields(q)[1]
    adapted = np.empty((len(x),*q.shape))
    r = x
    cache = []
    for i in layer.order:
        c = r @ j[i].T
        adapted[:,i] = q[i]+alpha[i]*c
        update = None
        if i!=layer.order[-1] or diagnose:
            h,g = layer.fields(adapted[:,i:i+1])
            new,scale,den = project(r,h[:,0])
            update = h[:,0],g[:,0],scale,den
        cache.append((i,r,c,update))
        if update is not None:
            r = new
    f = layer.features(adapted).reshape(len(x),-1)
    return f @ w+b, (adapted,f,j,cache,r)


def backward(layer,p,x,y):
    q,u,w,_ = p
    z,(adapted,f,j,cache,_) = sequential(layer,p,x)
    loss,delta,dq = head_grad(layer,w,z,adapted,f,y)
    dr = np.zeros_like(x)
    dj = np.zeros_like(j)
    du = np.zeros_like(u)
    alpha = rate(layer,u)
    for i,r,c,update in reversed(cache):
        if update is not None:
            h,g,scale,den = update
            t = (dr*h).sum(1,keepdims=True)/den
            dh = -scale*dr-t*(r-2*scale*h)
            dq[:,i] += np.einsum('bp,bdp->bd',dh,g)
            dr -= t*h
        du[i] = (dq[:,i]*c).sum(0)
        dc = dq[:,i]*alpha[i]
        dj[i] = dc.T @ r
        dr += dc @ j[i]
    du *= layer.rate_limit*sigmoid(u)*(1-sigmoid(u))
    base = dq.sum(0)
    for k in range(q.shape[1]):
        v = q.astype(complex)
        v[:,k] += 1e-20j
        base[:,k] += (dj*layer.fields(v)[1].imag/1e-20).sum((1,2))
    return loss,[base,du,f.T@delta,delta.sum(0)]


def setup(name,seed):
    layer,p = start('ring_center',seed)
    layer.bounded = True
    layer.order = ORDERS[name]
    p[1].fill(0)
    return layer,p


def train(name,seed,ds):
    layer,p = setup(name,seed)
    weights,r = fit(layer,seed,ds,initial=p,shuffle_seed=17001,epochs=60,
                    objective=backward if layer.order else loss_grad,
                    predict=sequential if layer.order else forward)
    return dict(r,name=name,seed=seed,weights=[a.tolist() for a in weights])


def evaluate(row,images,safe):
    layer,_ = setup(row['name'],row['seed'])
    p = list(map(np.asarray,row['weights']))
    fn = sequential if layer.order else forward
    x = images['base'][0][:100]
    t = process_time()
    for _ in range(20):
        fn(layer,p,x)
    row['us'] = (process_time()-t)*500
    for name,(x,y) in images.items():
        z,state = fn(layer,p,x)
        pred = z.argmax(1)
        row[name] = metrics(y[safe],pred[safe])
        if name=='base':
            row['full'] = metrics(y,pred)
            row['ce'] = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
            h = layer.fields(state[0])[0]
            r = x
            energy = [np.mean((r*r).sum(1))/2]
            for i in layer.order or range(4):
                r = project(r,h[:,i])[0]
                energy.append(np.mean((r*r).sum(1))/2)
            row['energy'] = energy
            if layer.order:
                layer.order = layer.order[::-1]
                row['swapped'] = metrics(y,sequential(layer,p,x)[0].argmax(1))
                layer.order = layer.order[::-1]


def run(tag,splits,seeds):
    ds = dict(train=data(sample(200,splits[0])),val=data(sample(50,splits[1])))
    images,safe = panel(splits[2])
    assert not keys(ds['train']) & keys(ds['val'])
    seen = keys(ds['train']) | keys(ds['val'])
    assert not any(keys(pair) & seen for pair in images.values())
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(train,m,s,ds) for s in seeds for m in ORDERS]
        rows = [j.result() for j in jobs]
    for row in rows:
        evaluate(row,images,safe)
    save(tag+'.json',dict(splits=splits,safe=int(safe.sum()),shuffle=17001,runs=rows))


if __name__ == '__main__':
    run('residual',(33001,33002,33003),(11,22,33,44,55,66))
    run('residual_check',(34001,34002,34003),(77,88,99,111,122,133))
