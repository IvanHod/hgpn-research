"""Fresh paired diagnostic separating window placement and within-window structure."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .rank_probe import ordinary, matched, s, read, save, controls, update, fit, probe, hit, interval
from .bend_rank import ranked, connected


def layouts(g,jac,perm):
    flip = np.arange(49).reshape(7,7)[:,::-1].ravel()
    yield 'original',g,jac
    yield 'shuffle',g[:,perm],jac[:,:,perm]
    swap = [1,0,3,2]
    yield 'swap',g[swap],jac[:,swap]
    yield 'local',g[:,flip],jac[:,:,flip]
    yield 'mirror',g[swap][:,flip],jac[:,swap][:,:,flip]


def radial(x):
    # Purely geometric control independent of any HGPN weights.
    axis = np.arange(14)-6.5
    radius = np.hypot(axis[:,None],axis[None,:])
    return (x*radius).sum((-2,-1))/x.sum((-2,-1))


def run(row,x,y):
    t = process_time()
    layers, _ = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    diffs = {}
    for batch in np.split(x.reshape(-1,14,14),40):
        cache = s.forward(layers,p,batch)[1]
        b,g,jac = cache[3],cache[6],cache[7]
        directions,perm = controls(row['seed'],g)
        op = s.project(b,np.eye(49))[0]
        values = dict(random=fit(op,directions),pixel=batch,radius=radial(batch))
        for name,f,j in layouts(g,jac,perm):
            values[name] = cache[1] if name=='original' else update(b,f,j,p)
        for key,value in values.items():
            a = value.reshape(16,2,-1)
            diffs.setdefault(key,[]).append(a[:,0]-a[:,1])
    scores = {}
    for key,rows in diffs.items():
        d = np.concatenate(rows)
        pred = probe(d[:128],y[0],d[128:])
        scores[key] = hit(pred.reshape(4,128),y[1:])
    return scores,process_time()-t


if __name__ == '__main__':
    rows = read('visible_geo_unit')['runs']
    report = dict(seeds=[r['seed'] for r in rows],base=172031)
    raw,y = map(np.stack,zip(*(ordinary(i) for i in range(172031,172036))))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for mode,x in [('raw',raw),('rank',ranked(raw))]:
            assert len({a.tobytes() for a in x.reshape(-1,196)}) == 1280
            jobs = [pool.submit(run,row,x,y) for row in rows]
            runs,times = zip(*(job.result() for job in jobs))
            d = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
            for k in ['random','shuffle','local','swap','mirror']:
                d['original-'+k] = d['original']-d[k]
            d['coherence'] = (d['original']+d['mirror']-d['swap']-d['local'])/2
            metrics = {}
            for k,v in d.items():
                metrics[k] = dict(mean=v.mean(),ci=interval(v),by_seed=v.mean((1,2)).tolist(),
                                  by_panel=v.mean((0,2)).tolist())
                print(mode,k,round(v.mean(),4),np.round(metrics[k]['ci'],4),flush=True)
            report[mode] = dict(cpu=times,connected=connected(x).mean(),metrics=metrics)
    x,y = map(np.stack,zip(*(matched(i) for i in range(172011,172016))))
    r = radial(x)
    report['matched_radius'] = hit(r[:,:,0]-r[:,:,1],y).reshape(5,2,64).mean(2).tolist()
    save('rank_layout.json',report)
