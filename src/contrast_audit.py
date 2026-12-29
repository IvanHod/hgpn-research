"""OPENBLAS_NUM_THREADS=1 python -m src.contrast_audit contrast [or contrast_check]."""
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
        k,s = row['kind'],row['seed']
        if k not in ('signed_set','unsigned_set'):
            continue
        layers = m.setup(s,8,16,k)[0]
        p = list(map(np.asarray,row['weights']))
        logits,(_,_,_,cache) = m.forward(layers,p,x)
        pred = logits.argmax(1)
        assert metrics(y,pred)==row['full']
        r = cache[2]
        xy = m.centers(8)
        item = dict(kind=k,seed=s)
        # Keep support-limited projections fixed, alter only coordinate tags.
        for name,coord in [('flip_x',xy*[-1,1]),('flip_y',xy*[1,-1]),
                           ('flip_both',-xy),('shuffle',xy[np.random.default_rng(42).permutation(32)])]:
            c = m.aggregate(r,p[4],spread=layers[1].spread,coords=coord)[0]
            if k=='unsigned_set' and name.startswith('flip'):
                np.testing.assert_allclose(c,cache[5],atol=1e-12)
            z = p[2]+1.2*m.sigmoid(p[3])*c
            changed = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
            item[name] = dict(metrics(y,changed),flip=(changed!=pred).mean())
        results.append(item)
    assert len(results)==6
    save(tag+'_axes.json',results)
    for k in ('signed_set','unsigned_set'):
        for name in ('flip_x','flip_y','flip_both','shuffle'):
            print(k,name,100*np.mean([[r[name]['acc'],r[name]['flip']]
                                     for r in results if r['kind']==k],axis=0))


if __name__=='__main__':
    report(sys.argv[1])
