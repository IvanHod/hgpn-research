"""Paired percentage point changes with shape-level bootstrap intervals."""
import json
import numpy as np
from .vertex import KINDS, save
from .run import out


def contrasts(a):
    return dict(offset=(a[1,0]+a[1,2])/2-a[1,1],
                rotation=(a[0,1]+a[2,1])/2-a[1,1],
                reinforce=(a[0,2]+a[2,0]-a[0,0]-a[2,2])/2)


def main():
    rows = []
    for tag in ('vertex','vertex_check'):
        info = json.loads((out/(tag+'.json')).read_text())
        n = len(info['quadrant'])
        ix = np.random.default_rng(info['panel_seed']+100).integers(n,size=(2000,n))
        for k in KINDS:
            pred = np.array([r['geometry'] for r in info['runs'] if r['kind']==k])
            assert pred.shape==(3,3,3,n)
            for metric,mask in [('line',pred==0),('all',pred!=1),('arc',pred==2),('cross',pred==3)]:
                effects = contrasts(100*mask.mean(0))
                for key,d in effects.items():
                    ci = np.percentile(d[ix].mean(1),[2.5,97.5])
                    rows.append(dict(tag=tag,kind=k,metric=metric,key=key,delta=d.mean(),
                                     interval=ci.tolist()))
                if metric=='line' or (k=='h1' and metric=='all'):
                    print(tag,k,metric,np.array([[r['delta'],*r['interval']] for r in rows[-3:]]).round(2))
    save('vertex_effects.json',rows)


if __name__=='__main__':
    main()
