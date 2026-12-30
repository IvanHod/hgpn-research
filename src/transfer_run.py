"""OPENBLAS_NUM_THREADS=1 python -m src.transfer_run 164001 (or 164002)."""
import sys
from time import process_time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .transfer import panels,blind,compare
from . import subspace as s
from .refit_report import read,seeds,save


def model(source,seed):
    layers,p = s.setup(seed,True,False)
    if source!='init':
        doc = read('refit_repeat' if source=='AC' else 'refit_one')
        row = next(r for r in doc['runs'] if r['seed']==seed)
        p = list(map(np.asarray,row['weights']))
    return layers,p


def evaluate(source,seed,panel):
    layers,p = model(source,seed)
    rows = []
    for label,name,x in panels(panel):
        start = process_time()
        full = compare(layers,p,x)
        elapsed = process_time()-start
        checks = [blind(layers,p,x,h) for h in range(4)]
        masked = {key:np.stack([a[key] for a in checks],1).tolist() for key in checks[0]}
        rows.append(dict(label=label,panel=name,full_cpu=elapsed,
                         masked_cpu=process_time()-start-elapsed,
                         full={k:v.tolist() for k,v in full.items()},masked=masked))
    return dict(source=source,seed=seed,rows=rows)


def main(panel):
    results = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in ('init','AC','AD'):
            jobs = [pool.submit(evaluate,name,seed,panel) for seed in seeds]
            for job in jobs:
                r = job.result()
                results.append(r)
                print(name,r['seed'],np.round([np.mean(a['masked']['adapted_best']) for a in r['rows']],3),flush=True)
    save('transfer_'+str(panel)+'.json',results)


if __name__=='__main__':
    main(int(sys.argv[1]))
