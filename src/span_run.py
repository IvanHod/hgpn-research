"""OPENBLAS_NUM_THREADS=1 python -m src.span_run AB (or AC, base)."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import subspace as s,interact_run,compare
from .run import fit,save

seeds = (77,88,99)
controls = [(8,0,'single'),(16,0,'single')]+[(8,32,k) for k in ('mean','ordered','dualchange')]
modes = ['geo_unit','sum_unit','geo_raw','sum_raw']


def train(mode,seed,ds):
    l,p = s.setup(seed,mode.startswith('geo'),mode.endswith('raw'))
    return fit(l,seed,ds,initial=p,objective=s.backward,predict=s.forward,
               shuffle_seed=17001,epochs=40,lr=.025)


def main(split):
    tag = 'span_'+split
    base = 101000 if split=='AB' else 102000
    if split=='base':
        interact_run.CASES[tag] = (base,seeds)
        return interact_run.main(tag,controls)
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for mode in modes:
            jobs = [pool.submit(train,mode,seed,ds) for seed in seeds]
            for seed,job in zip(seeds,jobs):
                p,r = job.result()
                l = s.setup(seed,mode.startswith('geo'),mode.endswith('raw'))[0]
                row = compare.evaluate(mode,seed,p,lambda x:s.forward(l,p,x)[0],r,images,safe)
                row.update(width=8,outputs=32,weights=[a.tolist() for a in p])
                rows.append(row)
                print(tag,mode,seed,row['full']['acc'],row['ce'],row['train_cpu_s'],flush=True)
            save(tag+'.json',dict(splits=splits,safe=int(safe.sum()),shuffle=17001,runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
