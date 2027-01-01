"""OPENBLAS_NUM_THREADS=1 python -m src.edge_run"""
from time import process_time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .transfer_run import model,panels,seeds
from .refit_report import read,out
import json
from .edge_probe import training,fit,measure


def run(source,seed,train,examples):
    layers,p = model(source,seed)
    start = process_time()
    params = fit(layers,p,train)
    fit_s = process_time()-start
    records = []
    for panel,label,name,x in examples:
        t = process_time()
        row = measure(layers,p,params,x)
        records.append(dict(panel=panel,label=label,name=name,cpu=process_time()-t,**row))
    return dict(source=source,seed=seed,fit_s=fit_s,records=records)


def compact(name,rows):
    # Only win/tie/loss enters the paired analysis. Retain all pair indices.
    for run in rows:
        for row in run['records']:
            for k,a in row['data'].items():
                if k!='supported':
                    gap = np.array(a)
                    row['data'][k] = np.where(abs(gap)<=1e-12,0,np.sign(gap)).astype(int).tolist()
    (out/name).write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n')


def main():
    train = training()
    examples = [(i,*a) for i in (164003,164004,165001,165002) for a in panels(i,128)
                if a[1]!='natural' or i>=165001]
    seen = set()
    for x in train:
        seen.add(np.rint(x*255).astype('uint8').tobytes())
    for _,_,_,batch in examples:
        assert not any(np.rint(x*255).astype('uint8').tobytes() in seen for x in batch)
    old = {(r['source'],r['seed'],r['panel'],r['label'],r['name']):r['data']
           for r in read('transfer_pairs')}
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ('init','AC','AD'):
            jobs = [pool.submit(run,source,seed,train,examples) for seed in seeds]
            for seed,job in zip(seeds,jobs):
                result = job.result()
                for r in result['records']:
                    if r['panel']<165000:
                        ref = old[source,seed,r['panel'],r['label'],r['name']]
                        for a,b in [('ridge_full','adapted_best'),('pixel','seam')]:
                            np.testing.assert_allclose(r['data'][a],ref[b],atol=1e-12)
                rows.append(result)
                print(source,seed,result['fit_s'],sum(a['cpu'] for a in result['records']),flush=True)
            compact('edge_'+source+'.json',rows[-3:])


if __name__=='__main__':
    main()
