"""Fresh disjoint pairs matched for intensity-weighted mean radius."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .rank_layout import radial, run, ranked, connected, interval, read, save
from .shapes import sample, render


def pairs(seed, *, include_raw=False, match_raw=False):
    rows = sample(1024,seed)
    labels = rows[:,0]
    take = (labels==1)|(labels==2)
    labels = labels[take]
    raw = render(rows[take],14)
    x = ranked(raw)
    radius = radial(raw if match_raw else x)
    ids = np.argsort(radius).reshape(-1,2)
    rng = np.random.default_rng(seed+1000)
    groups = []
    for sign in [-1,1]:
        subset = ids[np.diff(labels[ids],axis=1).ravel()==sign]
        assert len(subset)>=64
        groups.append(subset[rng.choice(len(subset),64,replace=False)])
    idx = np.concatenate(groups)
    idx[::2] = idx[::2,::-1].copy()
    idx = idx[rng.permutation(128)]
    y = labels[idx[:,0]]-labels[idx[:,1]]
    delta = radius[idx[:,0]]-radius[idx[:,1]]
    assert len(np.unique(idx))==256 and y.sum()==0 and (delta*y>0).sum()==64
    if include_raw:
        return raw[idx],x[idx],y
    return x[idx],y,abs(delta).mean()


if __name__=='__main__':
    ids = list(range(172041,172046))
    x,y,d = map(np.stack,zip(*(pairs(i) for i in ids)))
    assert len({a.tobytes() for a in x.reshape(-1,196)}) == 1280
    rows = read('visible_geo_unit')['runs']
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run,r,x,y) for r in rows]
        runs,times = zip(*(j.result() for j in jobs))
    a = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
    for k in ('random','shuffle','swap','local','mirror'):
        a['original-'+k] = a['original']-a[k]
    a['coherence'] = (a['original']+a['mirror']-a['swap']-a['local'])/2
    report = dict(ids=ids,cpu=times,seeds=[r['seed'] for r in rows],
                  radius_gap=d.tolist(),connected=connected(x).mean())
    for k,v in a.items():
        report[k] = dict(mean=v.mean(),ci=interval(v),by_seed=v.mean((1,2)).tolist(),
                         by_panel=v.mean((0,2)).tolist())
        print(k,round(v.mean(),4),np.round(report[k]['ci'],4))
    save('rank_radius.json',report)
