"""Control shared intensity using independently normalized tiles."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .trace_blank import run,panels,seeds,out
from .trace_match import assignment
from .transfer_report import save,stats


def normalize(x,shared):
    m = x.sum(-1,keepdims=True)
    assert m.min()>=1
    return x*((m.min(1,keepdims=True) if shared else 1.)/m)


def brightness(x):
    mass = x.sum(-1)
    results = []
    for h in range(4):
        u = np.delete(mass,h,axis=1).mean(1).reshape(-1,2,1)
        v = mass[:,h].reshape(-1,1,2)
        gap = assignment(-np.square(u-v))
        results.append((gap>1e-12)+.5*(np.abs(gap)<=1e-12))
    return np.stack(results,1)


def examples():
    for i in (166003,166004,166005,166006):
        for label,name,x in panels(i,128):
            if name=='matched':
                yield i,label,'fixed',normalize(x,False)
                if i>=166005:
                    yield i,label,'shared',normalize(x,True)


def main():
    batches = list(examples())
    summary = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ('AC','AD','init'):
            jobs = [pool.submit(run,source,seed,batches) for seed in seeds]
            rows = [job.result() for job in jobs]
            (out/f'mass66_{source}.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
            for label in (0,2):
                for first,name in [(166003,'fixed'),(166005,'fixed'),(166005,'shared')]:
                    group = [[a['data'] for row in rows for a in row['records']
                              if (a['panel'],a['label'],a['name'])==(i,label,name)]
                             for i in (first,first+1)]
                    key = f'{source}_{first}_{label}_{name}'
                    d = summary[key] = {}
                    for k in ('after_raw_signed','after_delta_norm','after_delta_flat','after_delta_reverse'):
                        d[k] = stats(.5+.5*np.array([[a[k] for a in g] for g in group]))
                    d['brightness'] = np.mean([brightness(x) for i,l,n,x in batches
                                               if first<=i<=first+1 and (l,n)==(label,name)])
                    print(key,*[round(100*d[k]['mean'],2) for k in list(d)[:-1]],d['brightness'],flush=True)
    save('mass66_summary.json',summary)


if __name__=='__main__':
    main()
