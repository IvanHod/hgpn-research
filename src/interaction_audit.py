"""OPENBLAS_NUM_THREADS=1 python -m src.interaction_audit"""
import json
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import save, out, metrics


def audit(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    assert len(doc['runs']) == 24
    x,y = dataset(doc['splits'])[1]['base']
    rows = []
    for row in doc['runs']:
        w,o,k,s = (row[j] for j in ('width','outputs','kind','seed'))
        layers = m.setup(s,w,o,k)[0]
        p = list(map(np.asarray,row['weights']))
        z,(_,_,_,cache) = m.forward(layers,p,x)
        assert metrics(y,z.argmax(1)) == row['full']
        if not o:
            continue
        r,params,corr = cache[2],cache[4],cache[5]
        perm = np.random.default_rng(34).permutation(4*w)
        rp = r.reshape(len(x),4*w,o,6)[:,perm].reshape(r.shape)
        err = np.abs(m.aggregate(rp,params)[0]-corr).max()
        if k != 'ordered':
            assert err < 1e-10
        pair = np.repeat(p[0][:1],2,axis=0)
        pair[1,1] += np.pi
        f = np.zeros((1,4,w,49))
        f[0,0,:2] = layers[0].fields(pair)[0]
        np.testing.assert_allclose(f.sum(2),0,atol=1e-12)
        v = m.responses(f,layers[1].fields(p[2])[1])[0]
        keep = np.arange(4*w)<2
        residual = np.linalg.norm(m.aggregate(v,params,keep)[0])
        if k == 'mean':
            assert residual < 1e-10
        rows.append(dict(width=w,kind=k,seed=s,perm_max=err,pair_norm=residual,
                         reverse=row['reverse'],remove=np.mean(row['removal'],0).tolist()))
    return rows


if __name__ == '__main__':
    data = {tag:audit(tag) for tag in ('direct','direct_check')}
    save('interaction_audit.json',data)
    for w in (4,8):
        for k in ('mean','set','ordered'):
            g = [r for a in data.values() for r in a if r['width']==w and r['kind']==k]
            print(w,k,max(r['perm_max'] for r in g),min(r['pair_norm'] for r in g),
                  max(r['pair_norm'] for r in g),
                  np.mean([r['reverse']+r['remove'] for r in g],0))
