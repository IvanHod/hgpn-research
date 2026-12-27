"""Paired differences in percentage points, resampling shapes, not model runs."""
import json
import numpy as np
from .geometry import KINDS
from .run import out,save


def differences(errors):
    thin_low,thin_high,thick_low,thick_high = errors
    return np.stack([(thick_low+thick_high-thin_low-thin_high)/2,
                     (thin_high+thick_high-thin_low-thick_low)/2])


def main():
    results = []
    for tag in ('geometry','geometry_check'):
        info = json.loads((out/(tag+'.json')).read_text())
        labels = np.array(info['labels'])
        for label in (1,2):
            n = int((labels==label).sum())
            ix = np.random.default_rng(info['panel_seed']+100+label).integers(n,size=(2000,n))
            for k in KINDS:
                pred = np.array([r['geometry']['paired'] for r in info['runs']
                                 if r['kind']==k])[:,:,labels==label]
                for metric,errors in [('confusion',pred==3-label),('all',pred!=label)]:
                    d = differences(errors.mean(0))*100
                    ci = np.percentile(d[:,ix].mean(-1),[2.5,97.5],axis=1).T
                    result = dict(tag=tag,label=label,n=n,kind=k,metric=metric,
                                  delta=d.mean(1).tolist(),interval=ci.tolist())
                    results.append(result)
                    if k=='h1' or metric=='confusion':
                        print(tag,label,k,metric,d.mean(1).round(2),ci.round(1).tolist())
    save('geometry_effects.json',results)


if __name__=='__main__':
    main()
