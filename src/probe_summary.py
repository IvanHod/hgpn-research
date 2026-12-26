import json
import sys
import numpy as np
from .probes import MODES
from .run import out


def summary(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    print('safe',info['safe'])
    for mode in MODES:
        rows = sorted([r for r in info['runs'] if r['kind']==mode],key=lambda r:r['seed'])
        for r in rows:
            assert r['epoch']==1+np.argmin([h[2] for h in r['history']])
            for k in ('full','base','right','left','down','up'):
                cm = np.array(r[k]['cm'])
                assert cm.sum()==(1600 if k=='full' else info['safe'])
                assert cm.trace()/cm.sum()==r[k]['acc']
        a = 100*np.array([[r[k]['acc'] for k in ('full','base','right','left','down','up')]
                          for r in rows])
        s = np.column_stack((a[:,0],a[:,2:].mean(1)))
        cm = np.sum([r['full']['cm'] for r in rows],0)
        print(mode,s.mean(0).round(2),s.std(0,ddof=1).round(2),a.mean(0).round(2),
              'errors',cm.sum(1)-cm.diagonal(),'ce s us compressed',
              np.mean([[r['ce'],r['train_cpu_s'],r['forward'],r.get('compressed',0)]
                       for r in rows],0).round(3), 'grad',round(max(h[-1] for r in rows
                       for h in r['history']),3),[r['epoch'] for r in rows])
        if mode=='corr':
            ref = s
        else:
            print('delta',(s-ref).mean(0).round(2),(s>ref).sum(0))


if __name__ == '__main__':
    summary(sys.argv[1] if len(sys.argv)>1 else 'probes')
