"""OPENBLAS_NUM_THREADS=1 python -m src.seam_run first|repeat"""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .seam import data,audit
from .visible_train import fit,controls,mac,s,interactions,save

CASES = [(8,32,'geo'),(8,32,'sum'),*controls]


def setup(case,seed):
    w,o,key = case
    if key in ('geo','sum'):
        m = s
        layers,p = s.setup(seed,key=='geo',False)
        cost = 166976
    else:
        m = interactions
        layers,p = m.setup(seed,*case)
        cost = mac(*case)+22*4*w*o*(key=='dualchange')
    p = list(p)
    p[-2:] = [p[-2][:,:2].copy(),p[-1][:2].copy()]
    return m,layers,p,cost-2*p[-2].shape[0]


def metrics(z,y):
    pred = z.argmax(1)
    cm = np.bincount(2*y+pred,minlength=4).reshape(2,2)
    diff = (z[:,1]-z[:,0]).reshape(-1,4)
    contrast = diff@np.array([1,-1,-1,1])/2
    return dict(acc=(pred==y).mean(),macro=(cm.diagonal()/cm.sum(1)).mean(),
                cm=cm.tolist(),ce=(np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean(),
                quartet=(pred==y).reshape(-1,4).all(1).mean(),
                contrast=contrast.mean(),margins=diff.tolist())


def run(case,seed,base,ds):
    m,layers,p,cost = setup(case,seed)
    p,report = fit(layers,seed,ds,initial=p,objective=m.backward,predict=m.forward,
                   shuffle_seed=base+100,epochs=10,lr=.025)
    report.update(seed=seed,params=sum(a.size for a in p),mac=cost)
    if m is s:
        report['weights'] = [a.tolist() for a in p]
    for k in ['test','near','tangent']:
        x,y = ds[k]
        t = process_time()
        z = np.concatenate([m.forward(layers,p,a)[0] for a in np.split(x,8)])
        elapsed = process_time()-t
        report[k] = metrics(z,y)
        report[k]['us'] = 1e6*elapsed/len(x)
    return report


def main(name):
    base,start = dict(first=(179011,791),repeat=(179051,794))[name]
    ds = data(base)
    audit(ds)
    doc = dict(base=base)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for case in CASES:
            key = case[2] if case[1] else 'single'+str(case[0])
            jobs = [pool.submit(run,case,seed,base,ds) for seed in range(start,start+3)]
            rows = doc[key] = [job.result() for job in jobs]
            print(key,[round(r['test']['acc'],3) for r in rows],sum(r['train_cpu_s'] for r in rows),flush=True)
            save('seam_'+name+'.json',doc)


if __name__=='__main__':
    main(sys.argv[1])
