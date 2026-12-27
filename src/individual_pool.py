"""Measure post-training dependence on distinct mixtures."""
import json
import numpy as np
from .channel_audit import compile_forward,setup,channels,render,sample,out,save


def pool(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    rows = sample(200,info['splits'][2])
    x,y = render(rows,14),rows[:,0].astype(int)
    records = []
    for r in info['runs']:
        if not r['learned']:
            continue
        layers = setup(2,r['seed'])[0]
        p = list(map(np.asarray,r['weights']))
        w = channels(p[4])
        avg = w.mean(0)
        ref = compile_forward(layers,p)(x).argmax(1)
        assert (ref==y).mean()==r['full']['acc']
        p[4] = np.log(avg)
        pred = compile_forward(layers,p)(x).argmax(1)
        records.append(dict(seed=r['seed'],mean=avg.tolist(),spread=np.sqrt(((w-avg)**2).mean()),
                            acc=(pred==y).mean(),flip=(pred!=ref).mean()))
    print(tag, np.mean([[r[k] for k in ('spread','acc','flip')] for r in records],0))
    save(tag+'_pool.json',records)


if __name__=='__main__':
    pool('individual')
    pool('individual_check')
