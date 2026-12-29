"""OPENBLAS_NUM_THREADS=1 python -m src.coordinate_probe coord [or coord_check]."""
import sys
import json
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import metrics,out,save
from .coordinate import variants


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    x,y = dataset(doc['splits'])[1]['base']
    results = []
    for row in doc['runs']:
        k,s = row['kind'],row['seed']
        if (8,16,k) not in variants:
            continue
        layers = m.setup(s,8,16,k)[0]
        p = list(map(np.asarray,row['weights']))
        logits,(_,_,_,cache) = m.forward(layers,p,x)
        pred = logits.argmax(1)
        assert metrics(y,pred)==row['full']
        r,c,a = cache[2],cache[5],cache[-1]
        v = r.reshape(a.shape)
        uniform = 4*v.mean(1)
        probes = []
        for j in range(6):
            changed = c.copy()
            changed[:,:,j] = uniform[:,:,j]
            z = p[2]+1.2*m.sigmoid(p[3])*changed
            alt = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
            probes.append(dict(metrics(y,alt),flip=(pred!=alt).mean()))
        results.append(dict(kind=k,seed=s,original=row['full']['acc'],uniform=probes))
    assert len(results)==9
    save(tag+'_probe.json',results)
    for _,_,k in variants:
        g = [r for r in results if r['kind']==k]
        print(k,'loss pp',np.round(100*np.mean([[r['original']-j['acc']
              for j in r['uniform']] for r in g],0),3))


if __name__=='__main__':
    report(sys.argv[1])
