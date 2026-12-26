"""OPENBLAS_NUM_THREADS=1 python -m src.envelopes"""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .carriers import start as carrier_start, forward, fit, keys, panel, sample, data, metrics, save

MODES = ('free','phase','radial','gabor','gabor_center','ring','ring_center')


def start(mode, seed):
    layer, params = carrier_start(mode.removesuffix('_local'), seed)
    layer.local_error = mode.endswith('_local')
    return layer, params


def trajectory(seed, mode, ds):
    layer, initial = start(mode,seed)
    path = []
    _, r = fit(layer,seed,ds,initial=initial,shuffle_seed=17001,snapshots=path,epochs=80)
    r.update(seed=seed, mode=mode)
    for budget in (40,80):
        ix = int(np.argmin([h[2] for h in r['history'][:budget]]))
        r[str(budget)] = dict(epoch=ix+1, weights=[p.tolist() for p in path[ix]])
    return r


def run(tag, splits, seeds, modes=MODES):
    ds = dict(train=data(sample(400,splits[0])), val=data(sample(100,splits[1])))
    images,safe = panel(splits[2])
    assert not keys(ds['train']) & keys(ds['val'])
    seen = keys(ds['train']) | keys(ds['val'])
    assert not any(keys(v) & seen for v in images.values())
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(trajectory,seed,mode,ds) for seed in seeds for mode in modes]
        runs = [j.result() for j in jobs]
    for r in runs:
        layer = start(r['mode'],r['seed'])[0]
        for budget in ('40','80'):
            row = r[budget]
            params = list(map(np.asarray,row['weights']))
            for name,(x,y) in images.items():
                pred = forward(layer,params,x)[0].argmax(1)
                row[name] = metrics(y[safe],pred[safe])
                if name=='base':
                    row['full'] = metrics(y,pred)
        x = images['base'][0]
        begin = process_time()
        for _ in range(50):
            forward(layer,params,x)
        r['us'] = (process_time()-begin)*1e6/(50*len(x))
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),runs=runs))


if __name__ == '__main__':
    run('envelopes',(24001,24002,24003),(11,22,33,44,55,66))
    run('envelopes_check',(25001,25002,25003),(77,88,99,111,122,133))
