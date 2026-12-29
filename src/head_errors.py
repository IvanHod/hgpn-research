"""OPENBLAS_NUM_THREADS=1 python -m src.head_errors heads [or heads_check]."""
import json
import sys
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import out,save,metrics


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    if tag=='heads':
        old = json.loads((out/'coord_check.json').read_text())
        assert old['splits']==doc['splits']
        doc['runs'].extend(old['runs'])
    x,y = dataset(doc['splits'])[1]['base']
    results = []
    controls = ('set','freqhead','anglehead','fullcoord','single')
    for seed in (77,88,99):
        predictions = {}
        for k in controls+('phasehead',):
            row, = [r for r in doc['runs'] if r['kind']==k and r['seed']==seed and r['width']==8]
            layers = m.setup(seed,8,row['outputs'],k)[0]
            p = list(map(np.asarray,row['weights']))
            pred = m.forward(layers,p,x)[0].argmax(1)
            assert metrics(y,pred)==row['full']
            predictions[k] = pred
        item = dict(seed=seed)
        right = predictions['phasehead']==y
        for k in controls:
            old = predictions[k]==y
            item[k] = dict(fixed=np.bincount(y[right & ~old],minlength=4).tolist(),
                           lost=np.bincount(y[old & ~right],minlength=4).tolist())
        results.append(item)
    save(tag+'_errors.json',results)
    for k in controls:
        print(k,*[np.sum([r[k][j] for r in results],0) for j in ('fixed','lost')])


if __name__=='__main__':
    report(sys.argv[1])
