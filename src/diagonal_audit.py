"""Ablate each contrast without changing the underlying projections."""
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
    for row in doc['runs']:
        if row['kind']!='xyd_set':
            continue
        layers = m.setup(row['seed'],8,16,'xyd_set')[0]
        p = list(map(np.asarray,row['weights']))
        logits,(_,_,_,cache) = m.forward(layers,p,x)
        pred = logits.argmax(1)
        assert metrics(y,pred)==row['full']
        item = dict(seed=row['seed'])
        for j,axis in enumerate('xyd'):
            for scale in (0,-1):
                q = p[4].copy()
                q[:,6+6*j:12+6*j] *= scale
                c = m.aggregate(cache[2],q,spread='xyd')[0]
                z = p[2]+1.2*m.sigmoid(p[3])*c
                alt = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
                key = ('off_' if scale==0 else 'invert_')+axis
                item[key] = dict(metrics(y,alt),flip=(alt!=pred).mean(),
                                 fixed=np.bincount(y[(alt==y)&(pred!=y)],minlength=4).tolist(),
                                 lost=np.bincount(y[(pred==y)&(alt!=y)],minlength=4).tolist())
        results.append(item)
    assert len(results)==3
    save(tag+'_axes.json',results)
    for k in results[0]:
        if k!='seed':
            print(k,100*np.mean([[r[k]['acc'],r[k]['flip']] for r in results],0))


if __name__=='__main__':
    report(sys.argv[1])
