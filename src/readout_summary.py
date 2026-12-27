import json
import numpy as np
from .readouts import NAMES,out


def summary(tag):
    rows = json.loads((out/(tag+'.json')).read_text())['runs']
    for k in NAMES:
        group = sorted([r for r in rows if r['name']==k],key=lambda r:r['seed'])
        for r in group:
            assert r['epoch']==1+np.argmin([v[2] for v in r['history']])
            cm = np.array(r['test']['cm'])
            assert cm.sum()==1600 and cm.trace()/1600==r['test']['acc']
        a = np.array([r['test']['acc'] for r in group])*100
        cm = np.sum([r['test']['cm'] for r in group],0)
        print(tag,k,a.round(2),round(a.mean(),2),round(a.std(ddof=1),2),
              np.mean([[r['ce'],r['train_cpu_s'],r['us']] for r in group],0).round(3),
              cm.sum(1)-cm.diagonal(),[r['epoch'] for r in group],
              round(max(v[-1] for r in group for v in r['history']),3))


if __name__=='__main__':
    for name in ('readouts','readouts_check','readouts_slow','readouts_slow_check'):
        summary(name)
