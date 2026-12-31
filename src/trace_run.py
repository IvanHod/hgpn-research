"""OPENBLAS_NUM_THREADS=1 python -m src.trace_run"""
from concurrent.futures import ProcessPoolExecutor
import json
from time import process_time
import numpy as np
from .trace_match import measure
from .transfer_run import model,panels,seeds
from .refit_report import read,out


def run(source,seed,examples):
    layers,p = model(source,seed)
    records = []
    for panel,label,name,x in examples:
        t = process_time()
        data = measure(layers,p,x)
        elapsed = process_time()-t
        result = {k:np.where(abs(a.astype(float))<=1e-12,0,np.sign(a.astype(float))).astype(int).tolist()
                  for k,a in data.items()}
        records.append(dict(panel=panel,label=label,name=name,cpu=elapsed,data=result))
    return dict(seed=seed,records=records)


def main():
    examples = [(i,*a) for i in (165001,165002,166001,166002) for a in panels(i,128)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ('init','AC','AD'):
            old = {(r['seed'],a['panel'],a['label'],a['name']):a['data']
                   for r in read('edge_'+source) for a in r['records']}
            jobs = [pool.submit(run,source,seed,examples) for seed in seeds]
            rows = [job.result() for job in jobs]
            for row in rows:
                for a in row['records']:
                    if a['panel']<166000:
                        ref = old[row['seed'],a['panel'],a['label'],a['name']]
                        for k,r in [('pixel','pixel'),('after_full_one','ridge_full'),
                                    ('supported','supported')]:
                            np.testing.assert_array_equal(a['data'][k],ref[r])
            (out/f'trace_{source}.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
            print(source,sum(a['cpu'] for r in rows for a in r['records']),flush=True)


if __name__=='__main__':
    main()
