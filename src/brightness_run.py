"""OPENBLAS_NUM_THREADS=1 python -m src.brightness_run rank (or raw, ordinary)."""
from concurrent.futures import ProcessPoolExecutor
import sys
from time import process_time
import numpy as np
from .brightness import MODES, panels
from .rank_probe import read, s, fit, probe
from .rank_radius import radial, connected
from .run import out

BASE = dict(rank=175011,raw=175021,ordinary=175031)


def extract(layers,p,x,directions):
    parts = {}
    for a in np.split(x.reshape(-1,14,14),40):
        logits,cache = s.forward(layers,p,a)
        _,z,_,b,norm,_,_,_,score,_,inner,_ = cache
        op = s.project(b,np.eye(49))[0]
        n,e = inner[3:5]
        features = dict(pixel=a,H=b*norm,B=b,P=op,G=z,local=n/(e+s.EPS),joint_score=score,
                        head=logits[:,2]-logits[:,1])
        for i,v in enumerate(directions):
            features['r'+str(i)] = fit(op,v)
        for k,v in features.items():
            t = v.reshape(16,2,-1)
            parts.setdefault(k,[]).append(t[:,0]-t[:,1])
    return {k:np.concatenate(blocks) for k,blocks in parts.items()}


def run(row,modes,y,base):
    start = process_time()
    seed = row['seed']
    layers,_ = s.setup(seed,True,False)
    p = list(map(np.asarray,row['weights']))
    rng = np.random.default_rng([base,seed])
    v = rng.normal(size=(5,4,49,48))
    v /= np.linalg.norm(v,axis=2,keepdims=True)
    result,ref = {},{}
    for mode in MODES:
        d = extract(layers,p,modes[mode],v)
        for key,a in d.items():
            if mode=='raw':
                ref[key] = a[:128].copy()
            if key=='head':
                pred = np.stack([a[128:,0]]*2)
            else:
                pred = np.stack([probe(train,y[0],a[128:]) for train in (a[:128],ref[key])])
            result.setdefault(key,[]).append(pred.reshape(2,4,128)*y[1:])
        del d
    return result,process_time()-start


def main(group):
    base = BASE[group]
    modes,y = panels(group,base)
    rows = read('visible_geo_unit')['runs']
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run,r,modes,y,base) for r in rows]
        runs,times = zip(*(j.result() for j in jobs))
    doc = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
    radius = np.stack([radial(modes[m]) for m in MODES])
    doc.update(cpu=times,ids=np.arange(base,base+5),seeds=[r['seed'] for r in rows],
               modes=MODES,y=y,delta=(radius[...,0]-radius[...,1])*y,
               connected=[connected(modes[m]).mean() for m in MODES],
               peak=[modes[m].max() for m in MODES])
    np.savez_compressed(out/('brightness_'+group+'.npz'),**doc)
    print(group,sum(times),flush=True)
    for key in ['pixel','H','P','G','head']:
        print(key,np.round((doc[key]>0).mean((0,3,4)).T,4),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
