"""Summarize paired runs and validate stored matrices."""
import json
import sys
import numpy as np
from .run import out


def summary(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    rows = info['runs']
    print('safe',info['safe'],'grad',max(h[-1] for r in rows for h in r.get('history',[])))
    def group(method,n):
        return sorted([r for r in rows if r['method']==method and len(r['orders'])==n],
                      key=lambda r:r['seed'])
    seeds = [r['seed'] for r in group('first',4)]
    for n in (4,3,2):
        for method in ('first','boundary','pruned','scratch','scratch_last','transfer','transfer_last'):
            runs = group(method,n)
            if not runs:
                continue
            assert [r['seed'] for r in runs] == seeds
            for r in runs:
                if 'epoch' in r:
                    assert r['epoch'] == np.argmin([h[2] for h in r['history']])+1
                for key in ('full','base','right','left','down','up'):
                    cm = np.array(r[key]['cm'])
                    assert cm.sum() == (1600 if key=='full' else info['safe'])
                    assert cm.trace()/cm.sum() == r[key]['acc']
            a = 100*np.array([r['full']['acc'] for r in runs])
            shifted = 100*np.array([[r[k]['acc'] for k in ('right','left','down','up')]
                                    for r in runs]).mean(1)
            if method=='scratch':
                ref = a
            if method=='transfer':
                print('paired', (a-ref).round(2), (a-ref).std(ddof=1).round(2))
            cm = np.sum([r['full']['cm'] for r in runs],axis=0)
            print(n,method, np.round([a.mean(),a.std(ddof=1),shifted.mean(),shifted.std(ddof=1)],2),
                  'errors',cm.sum(1)-cm.diagonal(), 'us',round(np.mean([r['us'] for r in runs]),3))
            if 'epoch' in runs[0]:
                print('epochs', [r['epoch'] for r in runs], 'CE',round(np.mean([
                    r['history'][r['epoch']-1][2] for r in runs]),3),
                    's',round(np.mean([r['train_cpu_s'] for r in runs]),3))


if __name__ == '__main__':
    summary(sys.argv[1] if len(sys.argv)>1 else 'tune')
