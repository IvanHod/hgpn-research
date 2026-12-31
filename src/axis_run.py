"""OPENBLAS_NUM_THREADS=1 python -m src.axis_run first (or repeat)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .axis_probe import layouts, adapt, contrast, s
from .rank_probe import read, save, fit, probe, hit, ordinary
from .rank_radius import pairs, radial, connected
from .transfer import bank
from .tiles import split


def run(row,x,y,base):
    start = process_time()
    seed = row['seed']
    layers,initial = s.setup(seed,True,False)
    trained = list(map(np.asarray,row['weights']))
    templates = [(tag,p,k,g,j) for tag,p in [('trained',trained),('initial',initial)]
                 for k,g,j in layouts(layers[1],p[2])]
    rng = np.random.default_rng([base,seed])
    random = rng.normal(size=(5,4,49,48))
    random /= np.linalg.norm(random,axis=2,keepdims=True)
    diffs = {}
    for batch in np.split(x.reshape(-1,14,14),40):
        b = bank(layers,trained,split(batch))
        op = s.project(b,np.eye(49))[0]
        vals = dict(pixel=batch)
        for tag,p,k,g,j in templates:
            vals[tag+'_'+k] = adapt(op,g,j,p)
            if tag=='trained':
                vals['sum_'+k] = adapt(op,g,j,p,False)
        for i,v in enumerate(random):
            vals['random'+str(i)] = fit(op,v)
        for k,v in vals.items():
            a = v.reshape(16,2,-1)
            diffs.setdefault(k,[]).append(a[:,0]-a[:,1])
    scores = {}
    for k,v in diffs.items():
        d = np.concatenate(v)
        assert d.shape == (640,196 if k=='pixel' else 192)
        pred = probe(d[:128],y[0],d[128:]).reshape(4,128)
        scores[k] = hit(pred,y[1:])
    return scores, process_time()-start


def summary(runs,strata):
    data = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
    data['random'] = np.mean([data['random'+str(i)] for i in range(5)],0)
    for tag in ['trained','initial','sum']:
        a = {k[len(tag)+1:]:v for k,v in data.items() if k.startswith(tag+'_')}
        for axis in 'xy':
            data[tag+'_C'+axis] = contrast(a,axis)
        data[tag+'_C'] = (contrast(a,'x')+contrast(a,'y'))/2
    ref = data['trained_original']
    for k in ['random','initial_original','sum_original','pixel']:
        data['vs_'+k] = ref-data[k]
    for k in ['initial','sum']:
        data['C_vs_'+k] = data['trained_C']-data[k+'_C']
    # Shared resamples for all comparisons. Resample banks and test pairs,
    # keeping panel, order, and (if matched) radius sign counts fixed.
    rng = np.random.default_rng(73)
    weights = np.zeros((3000,512))
    for label in np.unique(strata):
        ids = np.flatnonzero(strata.ravel()==label)
        weights[:,ids] = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),3000)/512
    seeds = rng.integers(6,size=(3000,6))
    result = {}
    for k,a in data.items():
        boot = weights@a.reshape(6,-1).T
        ci = np.quantile(np.take_along_axis(boot,seeds,1).mean(1),[.025,.975])
        result[k] = dict(mean=a.mean(),ci=ci.tolist(),by_seed=a.mean((1,2)).tolist(),
                         by_panel=a.mean((0,2)).tolist())
    return result


def main(stage):
    rows = read('visible_geo_unit')['runs']
    report = dict(seeds=[r['seed'] for r in rows])
    start = {'first':173011,'repeat':173031}[stage]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,base in [('radius',start),('ordinary',start+10)]:
            x,y = map(np.stack,zip(*[(pairs(i)[:2] if name=='radius' else ordinary(i))
                                    for i in range(base,base+5)]))
            assert len({a.tobytes() for a in x.reshape(-1,196)}) == 1280
            strata = np.arange(4)[:,None]*4+(y[1:]>0)
            r = radial(x)
            gap = r[:,:,0]-r[:,:,1]
            if name=='radius':
                strata += 2*(gap[1:]*y[1:]>0)
                assert np.all(np.bincount(strata.ravel())==32)
            jobs = [pool.submit(run,row,x,y,base) for row in rows]
            runs,times = zip(*(j.result() for j in jobs))
            metrics = summary(runs,strata)
            report[name] = dict(base=base,cpu=times,metrics=metrics,
                                gap=abs(gap).mean(),connected=connected(x).mean())
            save('axis_'+stage+'.json',report)
            for k in ['trained_original','trained_Cx','trained_Cy','trained_C','initial_C',
                      'sum_C','vs_random','vs_initial_original','vs_sum_original','C_vs_initial']:
                print(name,k,np.round([metrics[k]['mean'],*metrics[k]['ci']],4),flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
