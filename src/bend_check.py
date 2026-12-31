"""Separate local alignment, joint score and global parameter change."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .bend_run import IDS, dataset, fixed_area, features, hit, probe, interval, read, save, s
from .shapes import sample, render


def ordinary(seed):
    rows = sample(128, seed)
    pairs = np.stack([rows[rows[:,0]==label] for label in [1,2]],1)
    first = np.random.default_rng(seed+1000).permutation(np.arange(128)%2)
    pairs = pairs[np.arange(128)[:,None], first[:,None]^np.arange(2)]
    return render(pairs.reshape(-1,8),14).reshape(128,2,14,14), 2*first-1


def extract(layers,p,x):
    out = {}
    for batch in np.split(x.reshape(-1,14,14),40):
        values = features(layers,p,batch)
        cache = s.forward(layers,p,batch)[1]
        n,e = cache[10][3:5]
        values.update(local_fit=n/(e+s.EPS),gradient=cache[-1])
        for key,v in values.items():
            a = v.reshape(16,2,-1)
            out.setdefault(key,[]).append(a[:,0]-a[:,1])
    return {k:np.concatenate(v) for k,v in out.items()}


def check(row,x,y):
    start = process_time()
    layers = s.setup(row['seed'],True,False)[0]
    values = extract(layers,list(map(np.asarray,row['weights'])),x)
    scores = {}
    for key,d in values.items():
        pred = d[128:,0] if key=='head' else probe(d[:128],y[0],d[128:])
        scores[key] = hit(pred.reshape(4,128),y[1:])
    return scores, process_time()-start


def main():
    ids = list(range(171031,171036))
    ordinary_x, ordinary_y = map(np.stack,zip(*(ordinary(i) for i in ids)))
    raw,y = map(np.stack,zip(*(dataset(64,i) for i in IDS)))
    area = fixed_area(raw,171020).reshape(5,128,2,14,14)
    rows = read('visible_geo_unit')['runs']
    report = dict(ordinary_ids=ids,seeds=[r['seed'] for r in rows])
    with ProcessPoolExecutor(max_workers=3) as pool:
        for mode,x,labels in [('ordinary',ordinary_x,ordinary_y),('area',area,np.tile(y,(1,2)))]:
            assert len({v.tobytes() for v in x.reshape(-1,196)}) == 1280
            jobs = [pool.submit(check,r,x,labels) for r in rows]
            runs,times = zip(*(job.result() for job in jobs))
            d = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
            for a,b in [('local_fit','ridge'),('score','local_fit'),('G','local_fit'),
                        ('G','ridge'),('G','gradient'),('ridge','B')]:
                d[a+'-'+b] = d[a]-d[b]
            info = dict(cpu=times)
            for k,v in d.items():
                # Both translations share a geometry. Keep them together.
                if mode=='area':
                    v = v.reshape(6,4,2,64).mean(2)
                info[k] = dict(mean=v.mean(),ci=interval(v),by_seed=v.mean((1,2)).tolist(),
                               by_panel=v.mean((0,2)).tolist())
                print(mode,k,round(v.mean(),4), np.round(info[k]['ci'],4),flush=True)
            report[mode] = info
    save('bend_check.json',report)


if __name__ == '__main__':
    main()
