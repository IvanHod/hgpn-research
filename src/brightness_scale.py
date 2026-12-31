"""Post-hoc paired scale interaction on the validation panels."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .brightness_run import panels, read, s, radial, probe
from .brightness_report import bootstrap, correct, save


def run(row,images,y):
    t = process_time()
    layers,_ = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    hits = []
    for x in images:
        q = np.concatenate([s.forward(layers,p,b)[1][1]
                            for b in np.split(x.reshape(-1,14,14),40)])
        a = q.reshape(640,2,-1)
        d = a[:,0]-a[:,1]
        hits.append(correct(probe(d[:128],y[0],d[128:]).reshape(4,128)*y[1:]))
    return np.stack(hits),process_time()-t


if __name__=='__main__':
    report = {}
    rows = read('visible_geo_unit')['runs']
    with ProcessPoolExecutor(max_workers=3) as pool:
        for group,d in read('brightness_check').items():
            x,y = panels(group,d['base'])
            radius = np.stack([radial(a) for a in x.values()])
            stats = bootstrap(dict(y=y,delta=(radius[...,0]-radius[...,1])*y),group)
            images = [x[m]*scale for scale in (1.,.7) for m in ('mass','joint')]
            jobs = [pool.submit(run,r,images,y) for r in rows]
            runs,times = zip(*(job.result() for job in jobs))
            a,b,c,f = np.stack(runs,axis=1)
            for k,v in [('same',b-a),('reduced',f-c)]:
                np.testing.assert_allclose(v.mean((1,2)),d[k]['G']['by_seed'])
            report[group] = dict(cpu=times,interaction=stats((f-c)-(b-a)),
                                 mass=stats(c-a),joint=stats(f-b))
            print(group,[(k,np.round([v['mean'],*v['ci']],4))
                         for k,v in report[group].items() if k!='cpu'],flush=True)
    save('brightness_scale.json',report)
