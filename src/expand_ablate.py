"""Intervene on trained ordered models without changing other parameters."""
import json
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import metrics,out,save


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    if tag=='expand':
        old = json.loads((out/'paired_heads_check.json').read_text())
        assert old['splits']==doc['splits']
        doc['runs'].extend(old['runs'])
    x,y = dataset(doc['splits'])[1]['base']
    results = []
    for row in doc['runs']:
        if row['kind']!='ordered':
            continue
        o,s = row['outputs'],row['seed']
        layers = m.setup(s,8,o,'ordered')[0]
        item = dict(outputs=o,seed=s)
        for name,sl in [('base',slice(0,0)),('no_slot',slice(6,None)),('no_content',slice(0,6))]:
            p = list(map(np.asarray,row['weights']))
            p[4][:,sl] = 0
            pred = m.forward(layers,p,x)[0].argmax(1)
            item[name] = metrics(y,pred)
        assert item['base']==row['full']
        results.append(item)
    for o in (16,32):
        g = [r for r in results if r['outputs']==o]
        assert [r['seed'] for r in g]==[77,88,99]
        print(tag,o,100*np.mean([[r[k]['acc'] for k in ('base','no_slot','no_content')] for r in g],0))
    save(tag+'_ablate.json',results)


if __name__=='__main__':
    for tag in ('expand','expand_check'):
        report(tag)
