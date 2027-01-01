"""Crossed ridge calibration and frozen vs initial geometric banks."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .level_probe import panel,check,extract,probe,read,setup,CASES,save
from .run import out


def run(row,ds):
    t = process_time()
    _,layers,initial,_ = setup(CASES[0],row['seed'])
    result = {}
    for state,p in [('init',initial),('ce',list(map(np.asarray,row['weights'])))]:
        features = {}
        for name,(x,y) in ds.items():
            v = extract(layers,p,x)
            features[name] = {k:v[k] for k in ('geo_step','res_step')}
        for source in ('clean','moved'):
            for key,u in features[source].items():
                center = u.mean(0)
                for target in ('clean','moved'):
                    a = features['test_'+target][key]
                    scores = probe(u-center,2*ds[source][1]-1,a-center)
                    assert np.all(np.isfinite(scores))
                    result['_'.join((state,key,source,target))] = scores.reshape(-1,4)
    return result,process_time()-t


def main():
    doc,raw = {},{}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for tag,seed in [('first',180111),('repeat',180121)]:
            z = read('level_'+tag)
            ds = {}
            for mode in ('clean','moved'):
                ds[mode] = panel(z['base'],100,'mix',mode=='moved')
                ds['test_'+mode] = panel(seed,100,'mix',mode=='moved')
                check(dict(train=ds[mode],test=ds['test_'+mode]))
            jobs = [pool.submit(run,row,ds) for row in z['geo']]
            rows,cpu = zip(*(job.result() for job in jobs))
            report = doc[tag] = dict(seed=seed,cpu=cpu)
            for k in rows[0]:
                a = raw[tag+'_'+k] = np.stack([r[k] for r in rows])
                good = (a>0)==np.array([1,0,0,1])
                report[k] = dict(acc=good.mean(),by_seed=good.mean((1,2)).tolist(),
                                 gap=good[:,::2].mean(),bend=good[:,1::2].mean())
    np.savez_compressed(out/'level_transfer.npz',**raw)
    save('level_transfer.json',doc)


if __name__=='__main__':
    main()
