"""OPENBLAS_NUM_THREADS=1 python -m src.head_probe heads [or heads_check]."""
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
        if k not in m.SPECIAL:
            continue
        j = m.SPECIAL[k]
        layers = m.setup(s,8,16,k)[0]
        p = list(map(np.asarray,row['weights']))
        logits,(_,_,_,cache) = m.forward(layers,p,x)
        pred = logits.argmax(1)
        assert metrics(y,pred)==row['full']
        r,c,a = cache[2],cache[5],cache[-1]
        v = r.reshape(a.shape)
        shared,own = a[...,0],a[...,j]
        item = dict(kind=k,seed=s,tv=.5*np.abs(shared-own).sum(1).mean())
        for name,index,weights in [('share',j,shared),('uniform',j,1/32),('phase_uniform',1,1/32)]:
            changed = c.copy()
            changed[:,:,index] = 4*(weights*v[...,index]).sum(1)
            z = p[2]+1.2*m.sigmoid(p[3])*changed
            alt = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
            item[name] = dict(metrics(y,alt),flip=(pred!=alt).mean())
        results.append(item)
    assert len(results)==9
    save(tag+'_probe.json',results)
    for k in m.SPECIAL:
        g = [r for r in results if r['kind']==k]
        print(k,'tv',np.mean([r['tv'] for r in g]),'share uniform phase_uniform',
              100*np.mean([[r[j]['acc'] for j in ('share','uniform','phase_uniform')] for r in g],0))


if __name__=='__main__':
    report(sys.argv[1])
