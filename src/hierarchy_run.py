"""OPENBLAS_NUM_THREADS=1 python -m src.hierarchy_run"""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .hierarchy import setup, forward, backward
from .mixed import inside, keys
from .run import fit, save, sample, render, metrics


def data(rows):
    return render(rows,14), rows[:,0].astype(int)


def train(depth,seed,ds,learned=False):
    layers,p = setup(depth,seed)
    if learned:
        assert depth==2
        p.insert(4,np.zeros((8,4) if learned=="individual" else 4))
    weights,r = fit(layers,seed,ds,initial=p,shuffle_seed=17001,epochs=40,
                    objective=backward,predict=forward)
    return dict(r,learned=learned,depth=depth,seed=seed,weights=[a.tolist() for a in weights])


def dataset(splits):
    ds = dict(train=data(sample(200,splits[0])),val=data(sample(50,splits[1])))
    base = sample(200,splits[2])
    safe = np.ones(len(base),bool)
    images = {}
    for key,d in zip(('base','right','left','down','up'),[(0,0),(1,0),(-1,0),(0,1),(0,-1)],strict=True):
        rows = base.copy()
        rows[:,2:4] += np.array(d)/14
        safe &= np.array([inside(row) for row in rows])
        images[key] = data(rows)
    assert not keys(ds['train']) & keys(ds['val'])
    seen = keys(ds['train']) | keys(ds['val'])
    assert not any(keys(pair) & seen for pair in images.values())
    return ds, images, safe


def run(tag,splits,seeds,variants=((1,False),(2,False))):
    ds, images, safe = dataset(splits)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(train,d,s,ds,learned) for s in seeds for d,learned in variants]
        runs = [job.result() for job in jobs]
    for r in runs:
        layers = setup(r['depth'],r['seed'])[0]
        p = list(map(np.asarray,r['weights']))
        x = images['base'][0][:100]
        t = process_time()
        for _ in range(20):
            forward(layers,p,x)
        r['us'] = (process_time()-t)*500
        for k,(x,y) in images.items():
            z = np.vstack([forward(layers,p,b)[0] for b in np.split(x,8)])
            pred = z.argmax(1)
            r[k] = metrics(y[safe],pred[safe])
            if k=='base':
                r['full'] = metrics(y,pred)
                r['ce'] = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
    save(tag+'.json',dict(splits=splits,safe=int(safe.sum()),shuffle=17001,runs=runs))


if __name__=='__main__':
    run('hierarchy',(36001,36002,36003),(11,22,33))
    run('hierarchy_check',(37001,37002,37003),(44,55,66))
