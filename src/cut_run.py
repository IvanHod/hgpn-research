"""OPENBLAS_NUM_THREADS=1 python -m src.cut_run"""
import json
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .common_cut import measure
from .transfer_run import model,panels,seeds
from .refit_report import read,out
from .trace_mass import normalize


def examples():
    for panel in (166001,166002,167001,167002,167003,167004):
        for label,name,x in panels(panel,128):
            if name=='equal' or (panel<167000 and name!='matched'):
                continue
            yield panel,label,name,x
            if name=='matched' and panel>=167000:
                yield panel,label,'fixed',normalize(x,False)


def run(source,seed,batches):
    layers,p = model(source,seed)
    records = []
    for panel,label,name,x in batches:
        t = process_time()
        data = measure(layers,p,x,name=='matched')
        elapsed = process_time()-t
        outcomes = {}
        for k,v in data.items():
            a = v.astype(float)
            outcomes[k] = np.where(abs(a)<=1e-12,0,np.sign(a)).astype(int).tolist()
        records.append(dict(panel=panel,label=label,name=name,cpu=elapsed,data=outcomes))
    return dict(seed=seed,records=records)


if __name__=='__main__':
    batches = list(examples())
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ('init','AC','AD'):
            old = {(r['seed'],a['panel'],a['label']):a['data'] for r in read('trace_'+source)
                   for a in r['records'] if a['name']=='matched'}
            jobs = [pool.submit(run,source,seed,batches) for seed in seeds]
            rows = [j.result() for j in jobs]
            for row in rows:
                for a in row['records']:
                    if a['panel']<167000:
                        ref = old[row['seed'],a['panel'],a['label']]
                        for k in a['data']:
                            if 'center' in k:
                                np.testing.assert_array_equal(a['data'][k],ref[k.replace('center','trace')])
            (out/f'cut_{source}.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
            print(source,sum(a['cpu'] for r in rows for a in r['records']),flush=True)
