"""Frozen-bank probes. OPENBLAS_NUM_THREADS=1 python -m src.bend_run"""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .bend import dataset, fixed_area, equal_mass, probe, hit
from .visible_pairs import basis, s, read, save
from .tiles import split

IDS = range(171011, 171016)


def features(layers, p, x):
    logits, cache = s.forward(layers, p, x)
    _, z, f, b, norm, _, _, _, score, _, _, _ = cache
    u = basis(b)
    ridge = s.project(b, np.eye(49))[0]
    return dict(pixel=split(x), H=b*norm, B=b, span=u@u.swapaxes(-1,-2),
                ridge=ridge, score=score, G=z, head_input=f, head=logits[:,2]-logits[:,1])


def diffs(layers, p, x):
    # Consecutive images form a randomly ordered pair.
    out = {}
    for batch in np.split(x.reshape(-1,14,14), x.size//(196*32)):
        for k, a in features(layers,p,batch).items():
            v = a.reshape(16,2,-1)
            out.setdefault(k, []).append(v[:,0]-v[:,1])
    return {k:np.concatenate(v).reshape(5,2,-1,v[0].shape[1]) for k,v in out.items()}


def run(row, x, y):
    start = process_time()
    layers, init = s.setup(row['seed'], True, False)
    models = [init, list(map(np.asarray, row['weights']))]
    report = {}
    for state, p in zip(['init','trained'], models):
        d = diffs(layers,p,x)
        for key, a in d.items():
            test = a[1:].reshape(-1,a.shape[-1])
            for mode in (['frozen'] if key=='head' else ['mixed','inside']):
                if mode == 'frozen':
                    score = test[:,0]
                else:
                    n = 2 if mode=='mixed' else 1
                    score = probe(a[0,:n].reshape(-1,a.shape[-1]),np.tile(y[0],n),test)
                val = hit(score.reshape(4,2,-1),y[1:,None,:])
                report[state+'_'+key+'_'+mode] = val
        del d
    return report, process_time()-start


def summary(a):
    # seed, panel, placement, pair. Keep both translations together.
    return dict(mean=a.mean((0,1,3)).tolist(), by_seed=a.mean((1,3)).tolist(),
                by_panel=a.mean((0,3)).tolist())


def interval(a):
    rng = np.random.default_rng(71)
    # Bootstrap test geometry within each panel and initialization separately.
    b = np.zeros((3000, len(a)))
    for panel in a.transpose(1,2,0):
        weights = rng.multinomial(len(panel), np.full(len(panel),1/len(panel)),len(b))
        b += (weights @ panel)/len(panel)/a.shape[1]
    return np.quantile(np.take_along_axis(b,rng.integers(len(a),size=b.shape),1).mean(1),
                       [.025,.975]).tolist()


def main():
    rows = read('visible_geo_unit')['runs']
    out = dict(ids=list(IDS),seeds=[r['seed'] for r in rows])
    demo = {}
    for i in range(171001,171006):
        x,y = dataset(128,i)
        demo[i] = {}
        for k,a in [('raw',x),('mass',equal_mass(x))]:
            for f in [np.sum,np.max]:
                v = f(a,axis=(-1,-2))
                demo[i][k+f.__name__] = hit(v[:,:,0]-v[:,:,1],y).mean(1).tolist()
    out['pilot'] = demo
    data = [dataset(64,i) for i in IDS]
    raw,y = map(np.stack,zip(*data))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for mode, x in [('raw',raw),('area',fixed_area(raw,171020))]:
            assert len({a.tobytes() for a in x.reshape(-1,196)}) == x.size//196
            jobs = [pool.submit(run, r, x, y) for r in rows]
            results, times = zip(*(j.result() for j in jobs))
            d = {k:np.stack([r[k] for r in results]) for k in results[0]}
            for k in list(d):
                if k.startswith('trained'):
                    d['change'+k[7:]] = d[k]-d[k.replace('trained','init')]
            for left,right in [('ridge','B'),('span','B'),('G','ridge'),('G','B'),('score','ridge')]:
                d[left+'-'+right] = d['trained_'+left+'_mixed']-d['trained_'+right+'_mixed']
            report = {k:summary(v) for k,v in d.items()}
            for k,v in d.items():
                report[k]['ci'] = [interval(v[:,:,h]) for h in range(2)]
                report[k]['seam_minus_inside_ci'] = interval(v[:,:,1]-v[:,:,0])
                if 'inside' not in k:
                    print(mode,k,np.round(report[k]['mean'],4),flush=True)
            out[mode] = dict(cpu=times,metrics=report)
            save('bend_results.json',out)


if __name__ == '__main__':
    main()
