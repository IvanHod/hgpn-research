"""OPENBLAS_NUM_THREADS=1 python -m src.curve_run first|repeat"""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .step_run import GROUPS, panels, radial, read, first, downstream, s, probe, out
from .curvature import terms, coordinates, tangent


def batch(layers,p,x,u):
    layer = layers[0]
    d = first(layer,p,x)['delta']
    f,l,c = terms(layer,p[0],d)
    h,g = downstream(layers,p,d)
    full = h-f
    proj = coordinates(full,u)
    normal = full-np.einsum('btid,ipd->btip',proj,u)
    values = dict(pixel=x,linear=l,second=l+c,full=full,proj=proj,normal=normal,G=g)
    errors = []
    for t in (.25,.5,1.):
        exact = full if t==1 else layer.fields(p[0]+t*d)[0]-f
        rem = exact-t*l
        errors.append([np.sum(v*v) for v in (exact,rem,rem-t*t*c)])
    return values,np.array(errors)


def extract(layers,p,x,u):
    blocks,errors = {},[]
    for i,a in enumerate(np.split(x.reshape(-1,14,14),40)):
        features,e = batch(layers,p,a,u)
        if i>=8:
            errors.append(e)
        for k,v in features.items():
            pair = v.reshape(16,2,-1)
            blocks.setdefault(k,[]).append(pair[:,0]-pair[:,1])
    return {k:np.concatenate(b) for k,b in blocks.items()},np.sum(errors,axis=0)


def run(row,data,repeat):
    start = process_time()
    layers,_ = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    u,sigma = tangent(layers[0].fields(p[0])[1])
    results = dict(sigma=sigma)
    calibration = {}
    for group,(images,y) in data.items():
        for mode,x in images.items():
            diffs,e = extract(layers,p,x,u)
            results[group+'_'+mode+'_sse'] = e
            for k,v in diffs.items():
                tag = group+'_'+mode+'_'+k
                def predict(a,b):
                    return probe(a,b,v[128:]).reshape(4,128)*y[1:]
                results[tag] = predict(v[:128],y[0])
                if repeat and group!='ordinary':
                    calibration[group,mode,k] = v[:128].copy(),y[0]
                if repeat and group=='ordinary':
                    for source in GROUPS[:2]:
                        results[tag+'_'+source] = predict(*calibration[source,mode,k])
    results['cpu'] = process_time()-start
    return results


def main(name):
    base = dict(first=177011,repeat=177051)[name]
    rows = read('visible_geo_unit')['runs']
    data = {}
    doc = dict(seeds=[r['seed'] for r in rows],base=base)
    for i,group in enumerate(GROUPS):
        x,y = panels(group,base+10*i)
        data[group] = dict(M=x['mass'],R=x['joint']),y
        r = np.stack([radial(a) for a in x.values()])
        doc[group+'_delta'] = (r[...,0]-r[...,1])*y
        doc[group+'_y'] = y
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = [pool.submit(run,row,data,name=='repeat') for row in rows]
        values = [r.result() for r in runs]
    for k in values[0]:
        doc[k] = np.stack([v[k] for v in values])
        assert np.isfinite(doc[k]).all()
    np.savez_compressed(out/f'curve_{name}.npz',**doc)
    print(doc['cpu'],doc['sigma'].min())


if __name__=='__main__':
    main(sys.argv[1])
