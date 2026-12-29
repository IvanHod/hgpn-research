"""OPENBLAS_NUM_THREADS=1 python -m src.regroup support [or support_check]."""
import sys
import json
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import out,save,metrics


def check(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    x,y = dataset(doc['splits'])[1]['base']
    kinds = ('tied_set','dual_set') if tag.startswith('joint') else ('within_set','between_set')
    results = []
    for row in doc['runs']:
        k,s = row['kind'],row['seed']
        if k not in kinds:
            continue
        layers = m.setup(s,8,16,k)[0]
        p = list(map(np.asarray,row['weights']))
        logits,(_,_,_,cache) = m.forward(layers,p,x)
        correct = logits.argmax(1)==y
        assert metrics(y,logits.argmax(1))==row['full']
        r,a = cache[2],cache[-1]
        v = r.reshape(len(x),32,16,6)
        mu = np.einsum('bio,biod->bod',a,v)
        changes = []
        # Carry the original scores with each record. Only group membership changes.
        for seed in range(401,409):
            perm = np.random.default_rng(seed).permutation(32)
            rp = v[:,perm].reshape(r.shape)
            correction = 0
            for component,gain in m.terms(layers[1].spread,p[4][:,6:]):
                sigma = m.component_stats(rp,a[:,perm],mu,component)[-1]
                correction += gain*(sigma-.001)
            c = 4*(mu+correction)
            z = p[2]+1.2*m.sigmoid(p[3])*c
            pred = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
            changes.append(dict(permutation=seed,acc=(pred==y).mean(),
                                flip=(pred!=logits.argmax(1)).mean(),
                                fixed=int((~correct & (pred==y)).sum()),
                                lost=int((correct & (pred!=y)).sum())))
        results.append(dict(kind=k,seed=s,original=correct.mean(),changes=changes))
    assert len(results)==6
    for kind in kinds:
        g = [r for r in results if r['kind']==kind]
        acc = np.array([[t['acc'] for t in r['changes']] for r in g])
        flips = np.mean([t['flip'] for r in g for t in r['changes']])
        print(kind,100*acc.mean(),100*flips,100*(acc.mean(1)-[r['original'] for r in g]))
    save(tag+'_regroup.json',results)


if __name__=='__main__':
    check(sys.argv[1])
