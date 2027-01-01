"""Independent linear diagnostics after binary CE. No per-quartet centering."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .dual_joint import decompose,read,probe
from .seam_run import setup,CASES,metrics,data,save


def extract(layers,p,x):
    blocks = {}
    for a in np.split(x,len(x)//20):
        values = decompose(layers,p,a)
        for k,v in values.items():
            blocks.setdefault(k,[]).append(v.reshape(len(a),-1))
    return {k:np.concatenate(v) for k,v in blocks.items()}


def run(row,ds):
    t = process_time()
    m,layers,_ ,_ = setup(CASES[0],row['seed'])
    p = list(map(np.asarray,row['weights']))
    train,y = ds['train']
    calibration = extract(layers,p,train)
    doc = dict(seed=row['seed'])
    for group in ('test','near','tangent'):
        x,labels = ds[group]
        a = extract(layers,p,x)
        report = doc[group] = {}
        for k,v in a.items():
            u = calibration[k]
            center = u.mean(0)
            z = probe(u-center,2*y-1,v-center)
            z[abs(z)<1e-10] = 0
            report[k] = metrics(np.column_stack((-z,z))/2,labels)
            contrast = v.reshape(-1,4,v.shape[1])
            diff = contrast[:,0]-contrast[:,1]-contrast[:,2]+contrast[:,3]
            report[k]['interaction_rms'] = np.sqrt(np.mean(diff**2))
            if k.startswith('sum'):
                assert abs(diff).max()<1e-10 and not z.any()
        for k in ('geo_step','add_step'):
            q = p[2]+a[k].reshape(len(x),32,6)
            logits = layers[1].features(q).reshape(len(x),-1)@p[-2]+p[-1]
            report['head_'+k] = metrics(logits,labels)
        np.testing.assert_allclose(report['head_geo_step']['margins'],row[group]['margins'],atol=1e-10)
    doc['cpu'] = process_time()-t
    return doc


if __name__=='__main__':
    result = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in ('first','repeat'):
            z = read('seam_'+name)
            ds = data(z['base'])
            jobs = [pool.submit(run,row,ds) for row in z['geo']]
            result[name] = [job.result() for job in jobs]
    save('seam_probe.json',result)
