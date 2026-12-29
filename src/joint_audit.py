"""OPENBLAS_NUM_THREADS=1 python -m src.joint_audit joint [or joint_check]."""
import sys
import json
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import metrics,out,save


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    x,y = dataset(doc['splits'])[1]['base']
    results = []
    for seed in (77,88,99):
        item = dict(seed=seed)
        preds = {}
        for k in ('tied_set','pooled_set','dual_set'):
            row, = [r for r in doc['runs'] if r['kind']==k and r['seed']==seed]
            layers = m.setup(seed,8,16,k)[0]
            p = list(map(np.asarray,row['weights']))
            preds[k] = m.forward(layers,p,x)[0].argmax(1)
            assert metrics(y,preds[k])==row['full']
        # Reuse the dual checkpoint, independently muting one contribution.
        gains = p[4][:,6:].copy()
        item['opposite_sign'] = int((gains[:,:6]*gains[:,6:]<0).sum())
        for name,sl in [('no_within',slice(6,12)),('no_between',slice(12,18))]:
            p[4][:,6:] = gains
            p[4][:,sl] = 0
            item[name] = metrics(y,m.forward(layers,p,x)[0].argmax(1))
        for k in ('tied_set','pooled_set'):
            right = preds['dual_set']==y
            old = preds[k]==y
            item[k] = dict(fixed=np.bincount(y[right & ~old],minlength=4).tolist(),
                           lost=np.bincount(y[old & ~right],minlength=4).tolist())
        results.append(item)
    save(tag+'_components.json',results)
    for key in ('no_within','no_between'):
        print(key,100*np.mean([r[key]['acc'] for r in results]))
    for k in ('tied_set','pooled_set'):
        print(k,*[np.sum([r[k][j] for r in results],0) for j in ('fixed','lost')])
    print('opposite',sum(r['opposite_sign'] for r in results))


if __name__=='__main__':
    report(sys.argv[1])
