"""Separate G initialization from learned per-coordinate step sizes."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .axis_run import pairs, ordinary, probe, hit, s, read, save
from .bend_run import interval


def run(row,x,y):
    start = process_time()
    layers,init = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    diffs = dict(initial=[],step=[],geometry=[],trained=[],pixel=[])
    for a in np.split(x.reshape(-1,14,14),40):
        values = dict(pixel=a)
        for tag,base,other in [('trained',p,'geometry'),('initial',init,'step')]:
            params = list(p)
            params[2] = base[2]
            grad = s.first_score(layers,params,a)[-1]
            values[tag] = grad*4*s.sigmoid(base[3])
            values[other] = grad*4*s.sigmoid(init[3] if tag=='trained' else p[3])
        for k,v in values.items():
            # Constant G offsets cancel exactly in pair differences.
            d = v.reshape(16,2,-1)
            diffs[k].append(d[:,0]-d[:,1])
    scores = {}
    for k,v in diffs.items():
        d = np.concatenate(v)
        scores[k] = hit(probe(d[:128],y[0],d[128:]).reshape(4,128),y[1:])
    return scores,process_time()-start


if __name__=='__main__':
    rows = read('visible_geo_unit')['runs']
    out = dict(seeds=[r['seed'] for r in rows])
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,base in [('radius',173051),('ordinary',173061)]:
            x,y = map(np.stack,zip(*[(pairs(i)[:2] if name=='radius' else ordinary(i))
                                     for i in range(base,base+5)]))
            assert len({a.tobytes() for a in x.reshape(-1,196)})==1280
            jobs = [pool.submit(run,r,x,y) for r in rows]
            runs,times = zip(*(j.result() for j in jobs))
            d = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
            d['geometry_effect'] = (d['trained']+d['geometry']-d['initial']-d['step'])/2
            d['step_effect'] = (d['trained']+d['step']-d['initial']-d['geometry'])/2
            d['both_wrong'] = (1-d['trained'])*(1-d['pixel'])
            d['only_G_wrong'] = (1-d['trained'])*d['pixel']
            d['only_pixel_wrong'] = d['trained']*(1-d['pixel'])
            doc = dict(base=base,cpu=times)
            for k,v in d.items():
                doc[k] = dict(mean=v.mean(),ci=interval(v),by_seed=v.mean((1,2)).tolist())
                print(name,k,round(v.mean(),4),np.round(doc[k]['ci'],4),flush=True)
            out[name] = doc
    save('axis_cross.json',out)
