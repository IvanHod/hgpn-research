"""Compare paired predictions for individual vs shared gamma on the same images."""
import json
import sys
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import metrics,out,save


def compare(tag):
    data = json.loads((out/(tag+'.json')).read_text())
    spread = tag.startswith('spread')
    if tag=='spread':
        old = json.loads((out/'shared_check.json').read_text())
        assert old['splits']==data['splits']
        data['runs'].extend(r for r in old['runs'] if r['outputs']==16)
    if tag=='shared':
        old = json.loads((out/'mag_check.json').read_text())
        assert old['splits']==data['splits']
        data['runs'].extend(old['runs'])
    x,y = dataset(data['splits'])[1]['base']
    result = {}
    for kind in ('set','ordered'):
        changes = []
        for seed in (77,88,99):
            predictions = []
            prefixes = ('','spread_') if spread else ('mag_','shared_')
            for prefix in prefixes:
                k = prefix+kind
                row, = [r for r in data['runs'] if r['seed']==seed and r['kind']==k]
                layers = m.setup(seed,8,16,k)[0]
                p = list(map(np.asarray,row['weights']))
                pred = m.forward(layers,p,x)[0].argmax(1)
                assert metrics(y,pred)==row['full']
                predictions.append(pred)
            old,new = predictions
            gain = (new==y).astype(int)-(old==y).astype(int)
            changes.append(gain)
        a = np.array(changes)
        item = dict(fixed_by_class=[int((a[:,y==i]>0).sum()) for i in range(4)],
                    lost_by_class=[int((a[:,y==i]<0).sum()) for i in range(4)],
                    fixed_all=int((a==1).all(0).sum()),lost_all=int((a==-1).all(0).sum()),
                    per_seed_net=a.sum(1).tolist())
        result[kind] = item
        print(kind,item)
    save(tag+'_errors.json',result)


if __name__=='__main__':
    compare(sys.argv[1])
