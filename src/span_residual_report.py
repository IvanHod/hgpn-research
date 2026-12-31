"""OPENBLAS_NUM_THREADS=1 python -m src.span_residual_report"""
import numpy as np
from .transfer_report import read,save,stats


def report(source):
    runs = read('residual_'+source)
    output = {}
    for panel in [168001,168003]:
        for label in (0,2):
            for name in ('matched','fixed','natural','swap'):
                groups = [[a for r in runs for a in r['rows'] if
                           (a['panel'],a['label'],a['name'])==(i,label,name)]
                          for i in (panel,panel+1)]
                d = {k:np.array([[a['data'][k] for a in group] for group in groups])
                     for k in groups[0][0]['data']}
                tag = f'{panel}_{label}_{name}'
                rows = sum(groups,[])
                item = output[tag] = dict(min_rank=min(a['rank_min'] for a in rows),
                    max_cond=max(a['cond_max'] for a in rows),min_sigma=min(a['min_sigma'] for a in rows),
                    tiny=(d['energy']<1e-4).mean(),cpu=sum(a['cpu'] for a in rows))
                for method in ['svd','ridge']:
                    sub = item[method] = {}
                    for k,a in d.items():
                        if not k.startswith(method+'_'):
                            continue
                        key = k[len(method)+1:]
                        if key.endswith(('_one','_all')):
                            sub[key] = stats(a)
                        else:
                            sub[key] = dict(mean=a.mean(),windows=a.mean((0,1,2)).tolist(),
                                            p95=np.quantile(a,.95),maximum=a.max())
                    for region in ['grid','cut']:
                        errors = d[method+'_'+region]
                        pair = (errors[:,:,::2]+errors[:,:,1::2])/2
                        wins = d[method+'_seam_one']
                        sub[region+'_by_seam'] = {str(i):pair[wins==i].mean() for i in (0,1)}
                    sub['grid_beats_mean'] = (d[method+'_grid']<d[method+'_grid_mean']).mean()
                a,b = d['svd_grid'],d['ridge_grid']
                assert (a<=b+1e-7).all()
                item['relative_squared'] = dict(span=np.mean(a*a),regularization=np.mean(b*b-a*a))
                for key in ['grid_one','cut_one','seam_one','seam_all']:
                    item['delta_'+key] = stats(d['svd_'+key]-d['ridge_'+key])
                if name=='matched':
                    print(source,tag,*(round(item[m][k]['mean'],4) for m in ['svd','ridge']
                        for k in ['grid','grid_best','grid_mean','cut','grid_one','cut_one','seam_one','seam_all']))
    return output


if __name__=='__main__':
    save('span_residual_summary.json',{m:report(m) for m in ['init','AC','AD']})
