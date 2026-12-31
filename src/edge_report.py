"""Paired image bootstrap with seeds and quadrants kept together."""
import numpy as np
from .refit_report import read,save
from .transfer_report import stats


def win(x):
    return (x>1e-12)+.5*(np.abs(x)<=1e-12)


def report(source):
    runs = read('edge_'+source)
    output = {}
    print(source,'fit and eval CPU',sum(r['fit_s'] for r in runs),
          sum(r['cpu'] for run in runs for r in run['records']))
    for panels in [(164003,164004),(165001,165002)]:
        for label in [0,2]:
            for name in ['matched','equal','natural']:
                groups = [[r for run in runs for r in run['records'] if
                           (r['panel'],r['label'],r['name'])==(panel,label,name)] for panel in panels]
                if not groups[0]:
                    continue
                tag = f'{panels[0]}_{label}_{name}'
                data = {k:np.array([[r['data'][k] for r in g] for g in groups])
                        for k in groups[0][0]['data']}
                mask = data.pop('supported')
                item = output[tag] = dict(supported=int(mask.sum()//3),scores={},delta={},
                    min_rank=min(r['min_rank'] for g in groups for r in g))
                hits = {k:win(a) for k,a in data.items()}
                for k,a in hits.items():
                    values = item['scores'][k] = stats(a)
                    for key,idx in [('signal',mask),('empty_side',~mask)]:
                        if idx.any():
                            values[key] = a[idx].mean()
                    if k in groups[0][0]['mse']:
                        values['mse'] = np.mean([r['mse'][k] for g in groups for r in g])
                for k,other in [('ridge_edge','ridge_full'),('svd_edge','svd_full'),
                                ('unit','raw'),('ridge8','unit'),('ridge','svd'),
                                ('ridge','ridge8'),('ridge','ridge_rev'),('ridge','ridge_full')]:
                    item['delta'][k+'-'+other] = stats(hits[k]-hits[other])
                print(tag,item['supported'],*[round(100*hits[k].mean(),2) for k in
                    ('pixel','raw','unit','svd8','ridge8','svd','ridge','ridge_rev',
                     'svd_full','svd_edge','ridge_full','ridge_edge')])
    return output


if __name__=='__main__':
    save('edge_summary.json',{src:report(src) for src in ('init','AC','AD')})
