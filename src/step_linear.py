"""Diagnostic linearization of individual fields; never fed to the HGPN."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .step_run import GROUPS, panels, radial, read, first, s, probe
from .brightness_report import bootstrap, correct, save


def features(layer,p,x):
    q = p[0]
    delta = first(layer,p,x)['delta']
    f0,j = layer.fields(q)
    linear = np.einsum('btid,idp->btip',delta,j)
    full = layer.fields(q+delta)[0]-f0
    return dict(delta=delta,linear=linear,full=full,residual=full-linear)


def run(row,images,y):
    t = process_time()
    layer = s.setup(row['seed'],True,False)[0][0]
    p = list(map(np.asarray,row['weights']))
    result = []
    for x in images:
        blocks = [features(layer,p,a) for a in np.split(x.reshape(-1,14,14),40)]
        hit = {}
        for k in blocks[0]:
            a = np.concatenate([v[k] for v in blocks]).reshape(640,2,-1)
            d = a[:,0]-a[:,1]
            hit[k] = correct(probe(d[:128],y[0],d[128:]).reshape(4,128)*y[1:])
        result.append(hit)
    return result,process_time()-t


def main():
    rows = read('visible_geo_unit')['runs']
    report = dict(seeds=[r['seed'] for r in rows])
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,group in enumerate(GROUPS):
            base = 176091+10*i
            x,y = panels(group,base)
            radius = np.stack([radial(a) for a in x.values()])
            stats = bootstrap(dict(y=y,delta=(radius[...,0]-radius[...,1])*y),group)
            jobs = [pool.submit(run,r,[x['mass'],x['joint']],y) for r in rows]
            runs,times = zip(*(job.result() for job in jobs))
            d = {k:np.stack([a[k] for records in runs for a in records]).reshape(6,2,4,128)
                 for k in runs[0][0]}
            doc = dict(base=base,cpu=times)
            for k,a in d.items():
                doc[k] = dict(M=stats(a[:,0]),R=stats(a[:,1]),change=stats(a[:,1]-a[:,0]))
            for k,ref in [('linear','delta'),('full','linear')]:
                v = d[k]-d[ref]
                doc[k+'_minus_'+ref] = stats(v[:,1]-v[:,0])
            report[group] = doc
            save('step_linear.json',report)


if __name__=='__main__':
    main()
