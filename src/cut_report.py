"""Bootstrap by pair, keeping both panels separate within each replicate."""
import numpy as np
from .transfer_report import read,save,stats


def report(source):
    runs = read('cut_'+source)
    output = {}
    for panel in (166001,167001,167003):
        for label in (0,2):
            for name in ('matched','fixed','natural'):
                groups = [[a['data'] for run in runs for a in run['records']
                           if (a['panel'],a['label'],a['name'])==(i,label,name)]
                          for i in (panel,panel+1)]
                if not groups[0]:
                    continue
                tag = f'{panel}_{label}_{name}'
                d = {k:np.array([[a[k] for a in group] for group in groups]) for k in groups[0][0]}
                mask = d.pop('supported').astype(bool)
                hits = {k:.5+.5*a for k,a in d.items()}
                ref = hits['after_cut_all']
                item = output[tag] = dict(supported=int(mask.sum()//3),scores={},delta={})
                for k,a in hits.items():
                    v = item['scores'][k] = stats(a)
                    for key,idx in [('signal',mask),('empty',~mask)]:
                        if idx.any():
                            v[key] = a[idx].mean()
                for k in ('after_center_all','after_extrap_all','before_cut_all',
                          'after_cut_one','after_reverse_all','swap'):
                    if k in hits:
                        item['delta'][k] = stats(ref-hits[k])
                keys = ['before_center_all','before_cut_all','after_center_all','after_cut_all',
                        'after_extrap_all','after_cut_one','after_reverse_all','swap']
                print(source,tag,*[round(100*hits[k].mean(),2) for k in keys if k in hits],flush=True)
    return output


if __name__=='__main__':
    save('cut_summary.json',{source:report(source) for source in ('init','AC','AD')})
