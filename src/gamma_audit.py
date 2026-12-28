"""Test whether replacing per-output gamma with its mean changes frozen predictions."""
import json
import sys
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import out,save,metrics


def check(tag):
    data = json.loads((out/(tag+'.json')).read_text())
    x,y = dataset(data['splits'])[1]['base']
    results = []
    for row in data['runs']:
        k,s = row['kind'],row['seed']
        if not k.startswith('mag_'):
            continue
        layers = m.setup(s,8,16,k)[0]
        p = list(map(np.asarray,row['weights']))
        gamma = p[4][:,6].copy()
        pred = m.forward(layers,p,x)[0].argmax(1)
        assert metrics(y,pred)==row['full']
        item = dict(kind=k,seed=s,mean=gamma.mean(),sd=gamma.std())
        for name,v in [('shared',gamma.mean()),('reversed',gamma[::-1])]:
            p[4][:,6] = v
            altered = m.forward(layers,p,x)[0].argmax(1)
            item[name] = dict(metrics(y,altered),flip=(pred!=altered).mean())
        results.append(item)
        print(k,s,*np.round([gamma.mean(),gamma.std(),row['full']['acc'],
                             item['shared']['acc'],item['reversed']['acc']],4))
    assert len(results)==6
    save(tag+'_gamma.json',results)


if __name__=='__main__':
    check(sys.argv[1])
