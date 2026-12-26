"""OPENBLAS_NUM_THREADS=1 python -m src.steps"""
import numpy as np
from time import process_time
from concurrent.futures import ProcessPoolExecutor
from .envelopes import start, fit, forward, metrics, panel, keys, data, sample, save
from .model import rate
from .local import MODES


def train(mode,n,seed,ds):
    layer,p = start(mode,seed)
    layer.steps,layer.bounded = n,True
    p[1].fill(0)
    params,r = fit(layer,seed,ds,initial=p,epochs=30,shuffle_seed=17001)
    r.update(mode=mode,steps=n,seed=seed,weights=[a.tolist() for a in params])
    return r


def evaluate(r,images,safe):
    layer = start(r['mode'],r['seed'])[0]
    layer.steps,layer.bounded = r['steps'],True
    layer.rate_limit = r.get("limit",1.2)
    p = list(map(np.asarray,r['weights']))
    x = images['base'][0][:100]
    t = process_time()
    for _ in range(20):
        forward(layer,p,x)
    r['us'] = (process_time()-t)*500
    for name,(x,y) in images.items():
        logits,(q,corr,_) = forward(layer,p,x)
        pred = logits.argmax(1)
        r[name] = metrics(y[safe],pred[safe])
        if name == 'base':
            r['full'] = metrics(y,pred)
            r['ce'] = (np.logaddexp.reduce(logits,axis=1)-logits[np.arange(len(y)),y]).mean()
            a = rate(layer,p[1])
            r['mean_rate'] = a.mean()
            path = [p[0],p[0]+a*corr]
            if layer.steps==2:
                path.append(q)
            r['energy'] = [float(.5*((x[:,None,:]-layer.fields(z)[0])**2).sum(-1).mean())
                           for z in path]


def run(tag,splits,seeds):
    ds = dict(train=data(sample(200,splits[0])),val=data(sample(50,splits[1])))
    images,safe = panel(splits[2])
    assert not keys(ds['train']) & keys(ds['val'])
    seen = keys(ds['train']) | keys(ds['val'])
    assert not any(keys(pair) & seen for pair in images.values())
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(train,m,n,s,ds) for s in seeds for m in MODES for n in (1,2)]
        rows = [j.result() for j in jobs]
    for r in rows:
        evaluate(r,images,safe)
    save(tag+'.json',dict(splits=splits,safe=int(safe.sum()),runs=rows,shuffle=17001))


if __name__ == '__main__':
    run('steps',(28001,28002,28003),(11,22,33))
    run('steps_check',(29001,29002,29003),(44,55,66))
