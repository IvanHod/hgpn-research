"""OPENBLAS_NUM_THREADS=1 python -m src.readouts"""
import json
from time import process_time
import numpy as np
from .hierarchy import setup, split, merge, sigmoid
from .tiles import ring
from .hierarchy_run import data, keys, fit, sample, metrics, save
from .run import out

NAMES = ('first','separate','mean','second')


def extractor(row):
    layers,p = setup(2,row['seed'])[0],list(map(np.asarray,row['weights']))
    maps = []
    for i,layer in enumerate(layers):
        q,u = p[2*i:2*i+2]
        j = layer.fields(q)[1]*(1.2*sigmoid(u))[...,None]
        maps.append((q.ravel(),j.reshape(q.size,-1).T.copy()))
    axis = (np.arange(7)+.5)*2/7-1
    x,y = (v.ravel() for v in np.meshgrid(axis,axis))

    def extract(images,target=None):
        b = len(images)
        q,j = maps[0]
        a = (split(images).reshape(-1,49)@j+q).reshape(-1,4,6)
        result = {}
        if target in (None,'first'):
            result['first'] = layers[0].features(a).reshape(b,-1)
        if target=='first':
            return result
        h = ring(a,x,y).reshape(b,4,4,49)
        result['separate'] = h.reshape(b,-1)
        if target=='separate':
            return result
        result['mean'] = merge(h)
        if target=='mean':
            return result
        q,j = maps[1]
        z = (result['mean']@j+q).reshape(b,8,6)
        result['second'] = layers[1].features(z).reshape(b,-1)
        return result
    return extract


def linear(_,p,x):
    return x@p[0]+p[1],None


def objective(_,p,x,y):
    z = linear(None,p,x)[0]
    norm = np.logaddexp.reduce(z,axis=1)
    idx = np.arange(len(y)),y
    d = np.exp(z-norm[:,None])
    d[idx] -= 1
    d /= len(y)
    return (norm-z[idx]).mean(),[x.T@d,d.sum(0)]


def run(tag,source,seeds,lr=.025):
    info = json.loads((out/(source+'.json')).read_text())
    batches = [data(sample(n,s)) for n,s in zip((200,50,400),seeds,strict=True)]
    seen = set()
    for n,s in zip((200,50,200),info['splits'],strict=True):
        seen |= keys(data(sample(n,s)))
    for batch in batches:
        assert not seen & keys(batch)
        seen |= keys(batch)
    rows = []
    for model in info['runs']:
        if model['depth']!=2:
            continue
        extract = extractor(model)
        features = [extract(x) for x,_ in batches]
        for k in NAMES:
            train = features[0][k]
            mu,sd = train.mean(0),train.std(0).clip(1e-6)
            ds = {name:((f[k]-mu)/sd,y) for name,f,(_,y) in
                  zip(('train','val','test'),features,batches,strict=True)}
            init = [np.zeros((len(mu),4)),np.zeros(4)]
            p,r = fit(None,model['seed'],ds,initial=init,objective=objective,
                      predict=linear,lr=lr,epochs=60,shuffle_seed=17001)
            # Fold training-only normalization into the linear head.
            w = p[0]/sd[:,None]
            b = p[1]-mu@w
            x,y = ds['test']
            z = features[2][k]@w+b
            np.testing.assert_allclose(z,linear(None,p,x)[0],atol=1e-10)
            images = batches[2][0][:100]
            t = process_time()
            for _ in range(20):
                extract(images,k)[k]@w+b
            r.update(us=(process_time()-t)*500,seed=model['seed'],name=k,
                     weights=[w.tolist(),b.tolist()],test=metrics(y,z.argmax(1)),
                     ce=objective(None,p,x,y)[0])
            rows.append(r)
    save(tag+'.json',dict(source=source,lr=lr,splits=seeds,shuffle=17001,runs=rows))


if __name__=='__main__':
    run('readouts','hierarchy',(38001,38002,38003))
    run('readouts_check','hierarchy_check',(39001,39002,39003))
    run('readouts_slow','hierarchy',(38001,38002,38003),.0025)
    run('readouts_slow_check','hierarchy_check',(39001,39002,39003),.0025)
