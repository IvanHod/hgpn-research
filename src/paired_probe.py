"""Paired errors and substitution of one or both specialized distributions."""
import json
import sys
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import metrics,out,save


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    if tag=='paired_heads':
        old = json.loads((out/'heads_check.json').read_text())
        assert old['splits']==doc['splits']
        doc['runs'].extend(old['runs'])
    x,y = dataset(doc['splits'])[1]['base']
    results = []
    for s in (77,88,99):
        controls = {}
        for k in ('phasehead','set','fullcoord','single',*m.PAIRS):
            row, = [r for r in doc['runs'] if r['seed']==s and r['width']==8 and r['kind']==k]
            layers = m.setup(s,8,row['outputs'],k)[0]
            p = list(map(np.asarray,row['weights']))
            logits,(_,_,_,cache) = m.forward(layers,p,x)
            pred = logits.argmax(1)
            assert metrics(y,pred)==row['full']
            right = pred==y
            if k not in m.PAIRS:
                controls[k] = right
                continue
            item = dict(kind=k,seed=s)
            for name,base in controls.items():
                item[name] = dict(fixed=np.bincount(y[right & ~base],minlength=4).tolist(),
                                  lost=np.bincount(y[base & ~right],minlength=4).tolist(),
                                  delta_pp=100*(right.mean()-base.mean()))
            i,j = m.PAIRS[k]
            a = cache[-1]
            v = cache[2].reshape(a.shape)
            for key,indices in [('first',[i]),('second',[j]),('both',[i,j])]:
                c = cache[5].copy()
                for index in indices:
                    c[...,index] = 4*(a[...,0]*v[...,index]).sum(1)
                z = p[2]+1.2*m.sigmoid(p[3])*c
                alt = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
                item[key] = dict(metrics(y,alt),flip=(pred!=alt).mean())
            results.append(item)
    save(tag+'_probe.json',results)
    for k in m.PAIRS:
        rows = [r for r in results if r['kind']==k]
        print(k,'share first/second/both',
              np.round(100*np.mean([[r[j]['acc'] for j in ('first','second','both')] for r in rows],0),3))
        for name in controls:
            print(name,np.round([r[name]['delta_pp'] for r in rows],3),
                  *[np.sum([r[name][key] for r in rows],0) for key in ('fixed','lost')])


if __name__=='__main__':
    report(sys.argv[1])
