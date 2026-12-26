"""OPENBLAS_NUM_THREADS=1 python -m src.long_steps"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .steps import start, fit, evaluate, forward, metrics, sample, data, panel, keys, save

MODES = ('ring_center','ring_center_local')
CONFIG = {'two':(2,1.2),'half':(1,.6),'one':(1,1.2)}


def train(mode,name,seed,ds):
    layer,p = start(mode,seed)
    layer.steps,layer.rate_limit = CONFIG[name]
    layer.bounded = True
    p[1].fill(0)
    path = []
    _,r = fit(layer,seed,ds,initial=p,epochs=90,shuffle_seed=17001,snapshots=path)
    r.update(mode=mode,name=name,seed=seed)
    for budget in (30,60,90):
        ix = int(np.argmin([h[2] for h in r['history'][:budget]]))
        r[str(budget)] = dict(mode=mode,seed=seed,steps=layer.steps,limit=layer.rate_limit,
                              epoch=ix+1,weights=[a.tolist() for a in path[ix]])
    return r


def run(tag,splits,seeds):
    ds = dict(train=data(sample(200,splits[0])),val=data(sample(50,splits[1])))
    images,safe = panel(splits[2])
    assert not keys(ds['train']) & keys(ds['val'])
    seen = keys(ds['train']) | keys(ds['val'])
    assert not any(keys(pair) & seen for pair in images.values())
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(train,m,n,s,ds) for n in CONFIG for m in MODES for s in seeds]
        rows = [j.result() for j in jobs]
    for r in rows:
        for budget in ('30','60','90'):
            evaluate(r[budget],images,safe)
        if r['name']=='two':
            # Repeating the first direction twice without recomputation
            # equals the single full step at the same learned weights.
            layer = start(r['mode'],r['seed'])[0]
            layer.bounded = True
            p = list(map(np.asarray,r['90']['weights']))
            x,y = images['base']
            r['frozen'] = {}
            for name in ('one','half'):
                layer.steps,layer.rate_limit = CONFIG[name]
                r['frozen'][name] = metrics(y,forward(layer,p,x)[0].argmax(1))
    save(tag+'.json',dict(splits=splits,safe=int(safe.sum()),shuffle=17001,runs=rows))


if __name__ == '__main__':
    run('long_steps',(28001,28002,28003),(11,22,33))
    run('long_check',(30001,30002,30003),(77,88,99))
