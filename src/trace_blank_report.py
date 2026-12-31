"""Analyze panels 166003/4 with pairs as bootstrap units."""
import numpy as np
from .transfer_report import read,save,stats


def report(source):
    runs = read('blank66_'+source)
    output = {}
    for label in (0,2):
        for name in ('matched','equal','natural'):
            groups = [[r['data'] for run in runs for r in run['records']
                       if (r['panel'],r['label'],r['name'])==(i,label,name)]
                      for i in (166003,166004)]
            d = {k:np.array([[a[k] for a in g] for g in groups]) for k in groups[0][0]}
            signal = d.pop('supported').astype(bool)
            hits = {k:.5+.5*v for k,v in d.items()}
            item = output[f'{label}_{name}'] = dict(supported=int(signal.sum()//3),scores={},delta={})
            for k,a in hits.items():
                v = item['scores'][k] = stats(a)
                v['signal'] = a[signal].mean()
                if not signal.all():
                    v['empty'] = a[~signal].mean()
            for k in ('after_raw_signed','after_raw_norm','before_delta_norm',
                      'after_delta_flat','after_delta_reverse'):
                item['delta'][k] = stats(hits['after_delta_norm']-hits[k])
            keys = ['after_raw_signed','after_delta_signed','after_delta_abs','after_raw_norm',
                    'before_delta_norm','after_delta_norm','after_delta_reverse','after_delta_flat']
            print(source,label,name,*[round(hits[k].mean()*100,2) for k in keys])
    return output


if __name__=='__main__':
    save('blank66_summary.json',{k:report(k) for k in ('init','AC','AD')})
