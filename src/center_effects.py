"""Paired effects in percentage points, bootstrap by original shape."""
import json
import numpy as np
from .center import CASES,KINDS,decode,save
from .run import out


def contrasts(a):
    result = dict(rotation=(a[0,2]+a[2,2])/2-a[1,2])
    for i in (0,1):
        suffix = ('75','40')[i]
        result['shift'+suffix] = (a[1,i]+a[1,4-i])/2-a[1,2]
        near = (a[0,4-i]+a[2,i])/2
        far = (a[0,i]+a[2,4-i])/2
        result['near'+suffix] = near-far
    return result


def main():
    results = []
    for tag in CASES:
        data = json.loads((out/(tag+'.json')).read_text())
        q = np.array(data['quadrant'])
        rng = np.random.default_rng(data['panel_seed']+100)
        ix = rng.integers(len(q),size=(2000,len(q)))
        for k in KINDS:
            pred = decode([r for r in data['runs'] if r['kind']==k])
            for j,half in enumerate(data['halves']):
                p = pred[:,j]
                for metric,mask in [('line',p==0),('arc',p==2),('cross',p==3),('all',p!=1)]:
                    effects = contrasts(100*mask.mean(0))
                    for key,d in effects.items():
                        ci = np.percentile(d[ix].mean(1),[2.5,97.5])
                        results.append(dict(tag=tag,kind=k,half=half,metric=metric,key=key,
                                            delta=d.mean(),interval=ci.tolist(),
                                            quadrants=[d[q==i].mean() for i in range(4)]))
                    if metric=='line' or (metric=='all' and k=='h1'):
                        print(tag,k,half,metric,np.round([v.mean() for v in effects.values()],2),
                              np.round(results[-3]['interval'],2))
    save('center_effects.json',results)


if __name__=='__main__':
    main()
