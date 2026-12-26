import sys
import json
import numpy as np
from .run import out
from .residual import ORDERS


def summary(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    print(info['safe'],max(h[-1] for r in info['runs'] for h in r['history']))
    for name in ORDERS:
        rows = sorted([r for r in info['runs'] if r['name']==name],key=lambda r:r['seed'])
        for r in rows:
            assert r['epoch']==1+np.argmin([h[2] for h in r['history']])
            assert (np.diff(r['energy'])<=1e-12).all()
            for k in ('full','base','right','left','down','up'):
                cm = np.array(r[k]['cm'])
                assert cm.sum()==(1600 if k=='full' else info['safe'])
                assert cm.trace()/cm.sum()==r[k]['acc']
        a = 100*np.array([[r[k]['acc'] for k in ('full','base','right','left','down','up')]
                          for r in rows])
        s = np.column_stack((a[:,0],a[:,2:].mean(1)))
        cm = np.sum([r['full']['cm'] for r in rows],0)
        print(name,s.mean(0).round(2),s.std(0,ddof=1).round(2),a.mean(0).round(2),
              'errors',cm.sum(1)-cm.diagonal(),'ce s us',
              np.mean([[r['ce'],r['train_cpu_s'],r['us']] for r in rows],0).round(3),
              'energy',np.mean([r['energy'] for r in rows],0).round(3),[r['epoch'] for r in rows])
        if name=='parallel':
            ref = s
        else:
            print('delta',(s-ref).mean(0).round(2),(s>ref).sum(0),
                  'swapped',round(100*np.mean([r['swapped']['acc'] for r in rows]),2))


if __name__ == '__main__':
    summary(sys.argv[1] if len(sys.argv)>1 else 'residual')
