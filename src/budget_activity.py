"""Reproduce selected MLP2 checkpoints and count nonzero hidden activations."""
import json
import numpy as np
from . import compare
from .run import fit, out, save, render, sample


def audit(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    def data(n,seed):
        rows = sample(n,seed)
        return render(rows,14),rows[:,0].astype(int)
    a,b,c = info['splits']
    ds = dict(train=data(200,a),val=data(50,b))
    x,y = data(200,c)
    results = []
    for r in info['runs']:
        if r['kind']!='mlp2' or r['steps']!=640:
            continue
        seed = r['seed']
        p,t = fit('mlp2',seed,ds,initial=compare.init('mlp2',seed),epochs=80,
                  objective=compare.backward,predict=compare.forward,shuffle_seed=info['shuffle'])
        np.testing.assert_allclose(t['history'],r['history'],atol=1e-10,rtol=1e-10)
        z,(_,h,_) = compare.forward('mlp2',p,x)
        assert compare.metrics(y,z.argmax(1))==r['full']
        train = compare.forward('mlp2',p,ds['train'][0])[1][1]
        result = dict(seed=seed,acc=r['full']['acc'],train=(train>0).sum(0).tolist(),
                      test=(h>0).sum(0).tolist(),zero_by_class=[
                          int((h[y==i]==0).all(1).sum()) for i in range(4)],
                      bias_class=int(p[-1].argmax()))
        print(tag,result)
        results.append(result)
    save(tag+'_activity.json',results)


if __name__=='__main__':
    for tag in ('budget','budget_check'):
        audit(tag)
