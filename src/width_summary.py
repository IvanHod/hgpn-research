"""Run after width.py. Report accuracy and paired differences in pp."""
import json
import sys
import numpy as np
from .run import out
from .width import select


def summary(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    runs = info['runs']
    chosen = select(runs)
    print(tag, info['safe'], 'max grad', max(h[-1] for r in runs for h in r.get('history',[])))
    for method, n in [('fit',4),('fit',3),('fit',2),('prune',3),('prune',2)]:
        def matches(r):
            return r['method']==method and len(r['orders'])==n
        rows = sorted(filter(matches, chosen), key=lambda r:r['seed'])
        for r in rows:
            assert sum(np.size(p) for p in r['weights']) == 30*n+4
            for k in ('full','base','right','left','down','up'):
                cm = np.array(r[k]['cm'])
                assert cm.sum() == (1600 if k=='full' else info['safe'])
                assert cm.trace()/cm.sum() == r[k]['acc']
        scores = 100*np.array([[r[k]['acc'] for k in ('full','base','right','left','down','up')]
                              for r in rows])
        if n == 4:
            ref = scores
        delta = scores[:,0]-ref[:,0]
        cm = np.sum([r['full']['cm'] for r in rows],axis=0)
        print(method,n, 'orders', [''.join(map(str,r['orders'])) for r in rows],
              'mean', scores.mean(0).round(2), 'sd', scores.std(0,ddof=1).round(2),
              'delta', delta.round(2), 'errors', cm.sum(1)-cm.diagonal(),
              'train', round(np.mean([r.get('train_cpu_s',0) for r in runs if matches(r)]),3),
              'us', round(np.mean([r['us'] for r in rows]),3))


if __name__ == '__main__':
    summary(sys.argv[1] if len(sys.argv)>1 else 'width')
