"""OPENBLAS_NUM_THREADS=1 python -m src.probes"""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .carriers import Carrier, start, sample, panel, data, keys, fit, forward, metrics, save

MODES = ('corr','cycle','rotated','unit')


class Probes(Carrier):
    """Single-step projection bank. The second output contains probes, not derivatives."""
    def __init__(self, kind):
        super().__init__('ring_center')
        self.kind = kind
        angles = np.arange(6)*np.pi/3 + (np.pi/6 if kind=='rotated' else 0)
        self.mix = np.column_stack((np.cos(angles),np.sin(angles)))
        self.bounded = True

    def bank(self,q):
        h,j = super().fields(q)
        basis = np.stack((h,j[:,1]),axis=1)
        fields = self.mix @ basis
        scale = 1
        if self.kind=='unit':
            # Holomorphic extension for complex-step differentiation.
            scale = ((fields**2).sum(-1,keepdims=True)+1e-12)**-.5
        return basis, scale*self.mix, fields*scale

    def fields(self,q):
        if self.kind=='corr':
            return super().fields(q)
        if self.steps!=1 or self.local_error:
            raise ValueError('Cyclic probes require one correlation step')
        basis,_,fields = self.bank(q)
        return basis[:,0],fields


def train(kind,seed,ds):
    layer = Probes(kind)
    _,p = start('ring_center',seed)
    p[1].fill(0)
    path = []
    params,r = fit(layer,seed,ds,initial=p,shuffle_seed=17001,epochs=60,snapshots=path)
    r.update(seed=seed,kind=kind,weights=[a.tolist() for a in params])
    return r


def compressed(layer,p,x):
    q,u,w,b = p
    basis,mix,_ = layer.bank(q)
    responses = (x @ basis.reshape(8,49).T).reshape(-1,4,2)
    corr = np.einsum('bhk,hdk->bhd',responses,mix) if mix.ndim==3 else responses @ mix.T
    from .model import rate
    return layer.features(q+rate(layer,u)*corr).reshape(len(x),24) @ w+b


def evaluate(r,images,safe):
    layer = Probes(r['kind'])
    p = list(map(np.asarray,r['weights']))
    for name,(x,y) in images.items():
        z = forward(layer,p,x)[0]
        if layer.kind!='corr':
            np.testing.assert_allclose(z,compressed(layer,p,x),rtol=0,atol=1e-10)
        pred = z.argmax(1)
        r[name] = metrics(y[safe],pred[safe])
        if name=='base':
            r['full'] = metrics(y,pred)
            r['ce'] = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
    x = images['base'][0]
    for f in ([forward] if layer.kind=='corr' else [forward,compressed]):
        t = process_time()
        for _ in range(30):
            f(layer,p,x)
        r[f.__name__] = (process_time()-t)*1e6/(30*len(x))


def run(tag,splits,seeds):
    ds = dict(train=data(sample(200,splits[0])),val=data(sample(50,splits[1])))
    images,safe = panel(splits[2])
    assert not keys(ds['train']) & keys(ds['val'])
    seen = keys(ds['train']) | keys(ds['val'])
    assert not any(keys(pair) & seen for pair in images.values())
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(train,k,s,ds) for s in seeds for k in MODES]
        rows = [j.result() for j in jobs]
    for r in rows:
        evaluate(r,images,safe)
    save(tag+'.json',dict(splits=splits,safe=int(safe.sum()),shuffle=17001,runs=rows))


if __name__ == '__main__':
    run('probes',(31001,31002,31003),(11,22,33,44,55,66))
    run('probes_check',(32001,32002,32003),(77,88,99,111,122,133))
