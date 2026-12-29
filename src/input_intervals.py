"""Paired class-stratified image bootstrap conditional on three fixed seeds."""
import json
import sys
import numpy as np
from .expand_report import predict,case,out,save,dataset
from .expand_inputs import controls,variants


def intervals(correct,other,y):
    # Resample images, keeping all initialization pairs for one image together.
    diff = 100*(correct.astype(float)-other)
    avg = diff.mean(0)
    rng = np.random.default_rng(52)
    estimates = np.zeros(10000)
    for label in range(4):
        group = avg[y==label]
        assert len(group)==200
        estimates += rng.choice(group,(10000,200)).mean(1)/4
    return dict(pp=avg.mean(),percentile95=np.quantile(estimates,[.025,.975]).tolist(),
                omit_one=[np.delete(diff,i,0).mean() for i in range(3)])


def report(tag):
    def read(name):
        return json.loads((out/(name+'.json')).read_text())
    data = read(tag)
    x,y = dataset(data['splits'])[1]['base']
    for name in (('dualchange_base','dualchange_check') if tag=='expand_inputs'
                 else ('expand_inputs_base',)):
        old = read(name)
        assert old['splits']==data['splits']
        data['runs'].extend(old['runs'])
    hits = {}
    for key in controls+variants:
        rows = [r for r in data['runs'] if case(r)==key]
        assert [r['seed'] for r in rows]==[77,88,99]
        hits[key] = np.stack([predict(r,x,y)[0] for r in rows])
    summary = {}
    for w,o,k in variants:
        refs = [(8,32,k)]
        if k=='dualchange':
            refs.extend([(16,32,'set'),(16,32,'ordered'),(16,0,'single')])
        for base in refs:
            label = k+'16_vs_'+base[2]+str(base[0])
            stats = intervals(hits[w,o,k],hits[base],y)
            print(label,round(stats['pp'],3),np.round(stats['percentile95'],3),
                  np.round(stats['omit_one'],3))
            summary[label] = stats
    save(tag+'_intervals.json',summary)


if __name__=='__main__':
    report(sys.argv[1])
