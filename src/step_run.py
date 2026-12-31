"""OPENBLAS_NUM_THREADS=1 python -m src.step_run first (or repeat)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .step_cross import first, components, cross, downstream, s
from .brightness import panels
from .rank_probe import read, probe
from .rank_radius import radial
from .run import out

GROUPS = ('rank','raw','ordinary')


def extract(layers,p,x,tangent):
    jac = layers[0].fields(p[0])[1] if tangent else None
    parts = {}
    skipped = 0
    for a,b in zip(*(np.split(v.reshape(-1,14,14),40) for v in x)):
        values = {}
        for tag,z in [('M',a),('R',b)]:
            r = first(layers[0],p,z)
            r['norm'],r['unit'] = components(r['delta'],jac)
            values.update({k+tag:v for k,v in r.items()})
        steps,ok = cross(values['deltaM'],values['deltaR'],jac)
        skipped += int((~ok).sum())
        for tag,delta in steps.items():
            values['H'+tag],values['G'+tag] = downstream(layers,p,delta)
        for k,v in values.items():
            block = v.reshape(16,2,-1)
            parts.setdefault(k,[]).append(block[:,0]-block[:,1])
    return {k:np.concatenate(v) for k,v in parts.items()},skipped


def run(row,data,repeat):
    t = process_time()
    layers = s.setup(row['seed'],True,False)[0]
    p = list(map(np.asarray,row['weights']))
    result,calibration = {},{}
    for group,(images,y) in data.items():
        # Repeat both metrics on the same fresh rows to isolate metric effects.
        for metric in (['euclid','field'] if repeat else ['euclid']):
            values,n = extract(layers,p,images,metric=='field')
            prefix = group+'_'+metric+'_'
            result[prefix+'skip'] = n
            for k,d in values.items():
                calibration[group,metric,k] = (d[:128].copy(),y[0])
                def predict(source,feature):
                    return probe(*calibration[source,metric,feature],d[128:]).reshape(4,128)*y[1:]
                result[prefix+k] = predict(group,k)
                if k.endswith('R'):
                    result[prefix+'fixed_'+k] = predict(group,k[:-1]+'M')
                if group=='ordinary' and k[0] in 'HG':
                    for source in GROUPS[:2]:
                        result[prefix+source+'_'+k] = predict(source,k)
            del values
    return result,process_time()-t


def main(stage):
    repeat = {'first':False,'repeat':True}[stage]
    rows = read('visible_geo_unit')['runs']
    data = {}
    doc = dict(seeds=[r['seed'] for r in rows])
    for i,group in enumerate(GROUPS):
        base = 176011+10*i+40*repeat
        x,y = panels(group,base)
        data[group] = ((x['mass'],x['joint']),y)
        radius = np.stack([radial(a) for a in x.values()])
        doc[group+'_delta'] = (radius[...,0]-radius[...,1])*y
        doc[group+'_y'] = y
        doc[group+'_ids'] = np.arange(base,base+5)
    assert len({a.tobytes() for x,_ in data.values() for a in x[0].reshape(-1,196)})==3840
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run,row,data,repeat) for row in rows]
        runs,times = zip(*(job.result() for job in jobs))
    doc.update({k:np.stack([r[k] for r in runs]) for k in runs[0]})
    np.savez_compressed(out/('step_'+stage+'.npz'),cpu=times,**doc)
    for group in GROUPS:
        prefix = group+'_euclid_'
        print(group,{k:round(float((doc[prefix+k]>0).mean()),4)
                     for k in ['pixelM','pixelR','corrM','corrR','HM','HL','HD','HR','GM','GL','GD','GR']})


if __name__=='__main__':
    main(sys.argv[1])
