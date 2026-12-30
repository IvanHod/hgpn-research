"""Cluster by original shape or pair, keeping the same seeds and quadrants."""
import numpy as np
from .refit_report import read,save


def stats(a):
    # panel, initialization, shape (or pair), optional quadrant
    a = np.array(a)
    if a.ndim==4:
        a = a.mean(3)
    x = a.mean(1)
    rng = np.random.default_rng(64)
    boot = np.mean([rng.choice(v,(5000,len(v))).mean(1) for v in x],axis=0)
    return dict(mean=a.mean(),ci=np.quantile(boot,[.025,.975]).tolist(),
                by_panel=x.mean(1).tolist(),by_seed=a.mean((0,2)).tolist())


def main():
    runs = [read('transfer_'+str(i)) for i in [164001,164002]]
    pairs = read('transfer_pairs')
    result = {}
    for source in ['init','AC','AD']:
        for label in [0,2]:
            for name in ['natural','matched','equal']:
                key = f'{source}_{label}_{name}'
                group = [[a for r in run if r['source']==source for a in r['rows']
                          if a['label']==label and a['panel']==name] for run in runs]
                def get(mode,k):
                    return np.array([[a[mode][k] for a in g] for g in group])
                item = result[key] = {}
                for mode in ['full','masked']:
                    for k in ['initial_mean','initial_best','adapted_mean','adapted_best']:
                        item[mode+'_'+k] = stats(get(mode,k))
                    item[mode+'_difference'] = stats(get(mode,'adapted_best')-get(mode,'adapted_mean'))
                mask = get('masked','present')
                for tag,idx in [('signal',mask),('blank',~mask)]:
                    if idx.any():
                        item[tag] = dict(count=int(idx.sum()//3),
                            mean=get('masked','adapted_mean')[idx].mean(),
                            best=get('masked','adapted_best')[idx].mean(),
                            gap=get('masked','adapted_best_gap')[idx].mean(),
                            tiny=(get('masked','adapted_energy')[idx]<1e-4).mean())
                if name!='natural':
                    wins = {}
                    for k in ['seam','initial_mean','initial_best','adapted_mean','adapted_best']:
                        gap = np.array([[r['data'][k] for r in pairs if r['source']==source
                            and r['panel']==i and r['name']==name and r['label']==label]
                            for i in [164003,164004]])
                        wins[k] = (gap>1e-12)+.5*(np.abs(gap)<=1e-12)
                        item['pair_'+k] = stats(wins[k])
                        item['pair_'+k]['gap'] = gap.mean()
                    item["pair_step"] = stats(wins["adapted_best"]-wins["initial_best"])
                print(key,*[round(100*v['mean'],2) for k,v in item.items() if k in
                    ['full_adapted_mean','full_adapted_best','masked_adapted_mean',
                     'masked_adapted_best','pair_seam','pair_initial_best','pair_adapted_mean','pair_adapted_best']])
    save('transfer_summary.json',result)
    rows = read('transfer_controls')
    for name in sorted({r['model'] for r in rows}):
        for source in ['AC','AD']:
            g = [r for r in rows if r['source']==source and r['model']==name]
            print(source,name,np.round(np.mean([[r['acc'],r['ce'],r['us']] for r in g],0),4))
    print('seconds',np.sum([[a['full_cpu'],a['masked_cpu']] for run in runs for r in run for a in r['rows']],0))


if __name__=='__main__':
    main()
