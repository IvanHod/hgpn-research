"""Unlabelled calibration of expected relative SVD residual, frozen before testing."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .residual_run import local,maps,query,compare,norm2,model,seeds,panels
from .transfer import split,render,sample
from .transfer_report import stats,save


def calibrate(layers,p,train):
    b,_ = local(layers,p,train)
    svd = maps(b)[0][0]
    return (b@svd).mean(0)


def select(prior,g):
    capture = (g*(prior@g)).sum(1)/np.maximum(norm2(g),1e-14)
    return capture.argmax(1)


def run(source,seed,train,tests):
    layers,p = model(source,seed)
    t = process_time()
    prior = calibrate(layers,p,train)
    rows = []
    for x in tests:
        b,e = local(layers,p,x)
        svd = maps(b)[0][0]
        windows = []
        for h in range(4):
            g,cut,w = query(layers,p,b,h)
            idx = select(prior[h],g[:,h])
            row = {'changed':(idx!=w).reshape(-1,2).mean(1)}
            for name,choice in [('visible',w),('prior',idx)]:
                result = compare(b,e,svd,g,cut,h,choice)
                for k in ['grid','cut','grid_one','seam_one']:
                    row[name+'_'+k] = result[k].reshape(len(x)//2,-1).mean(1)
            windows.append(row)
        rows.append({k:np.stack([a[k] for a in windows],1) for k in windows[0]})
    return rows,process_time()-t


def main():
    train = split(render(sample(128,168000),14))
    tests = [x for i in [168005,168006,168007,168008] for label,name,x in panels(i,64)
             if name=='matched']
    seen = {x.tobytes() for x in train}
    assert not any(x.tobytes() in seen for batch in tests for x in batch)
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ['AC','AD','init']:
            jobs = [pool.submit(run,source,seed,train,tests) for seed in seeds]
            rows,times = zip(*(job.result() for job in jobs))
            for i,name in enumerate(['line','arc']):
                a = {k:np.array([[run[j][k] for run in rows] for j in range(i,8,2)])
                     for k in rows[0][0]}
                for k in ['grid','cut','grid_one','seam_one']:
                    a['delta_'+k] = a['prior_'+k]-a['visible_'+k]
                d = {k:stats(v) for k,v in a.items()}
                report[source+'_'+name] = dict(cpu=times,metrics=d)
                print(source,name,[(k,round(v['mean'],4)) for k,v in d.items()],flush=True)
    save('residual_prior.json',report)


if __name__=='__main__':
    main()
