"""Image-pair bootstrap, repeated seeds and positions kept together."""
import numpy as np
from .transfer_report import read,save,stats


def report(source,prefix='trace',panels=(165001,166001)):
    runs = read(prefix+'_'+source)
    output = {}
    for panel in panels:
        for label in (0,2):
            for name in ('matched','equal','natural'):
                key = f'{panel}_{label}_{name}'
                group = [[r['data'] for run in runs for r in run['records']
                          if (r['panel'],r['label'],r['name'])==(i,label,name)]
                         for i in (panel,panel+1)]
                d = {k:np.array([[a[k] for a in g] for g in group]) for k in group[0][0]}
                mask = d.pop('supported').astype(bool)
                hits = {k:.5+.5*a for k,a in d.items()}
                item = output[key] = dict(n_supported=int(mask.sum()//3),scores={},delta={})
                for k,a in hits.items():
                    v = item['scores'][k] = stats(a)
                    for tag,idx in [('both',mask),('empty',~mask)]:
                        if idx.any():
                            v[tag] = a[idx].mean()
                target = hits['after_trace_all']
                for k,a in hits.items():
                    if k!='after_trace_all':
                        item['delta'][k] = stats(target-a)
                keys = ['after_full_one','after_full_all','before_trace_one','before_trace_all',
                        'after_trace_one','after_trace_all','after_reverse_all',
                        'after_mismatch_all','after_magnitude_all']
                print(source,key,*[round(100*hits[k].mean(),2) for k in keys if k in hits])
    return output


if __name__=='__main__':
    save('trace_summary.json',{name:report(name) for name in ('init','AC','AD')})
