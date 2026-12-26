import sys
import json
import numpy as np
from .run import out


def summary(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    print(info['safe'])
    scores = {}
    for mode in ('free','phase','radial','gabor'):
        runs = sorted([r for r in info['runs'] if r['mode']==mode],key=lambda r:r['seed'])
        for r in runs:
            assert sum(np.size(p) for p in r['weights']) == (124 if mode=='free' else 148)
            for key in ('full','base','right','left','down','up'):
                cm = np.array(r[key]['cm'])
                assert cm.sum() == (1600 if key=='full' else info['safe'])
                assert cm.trace()/cm.sum() == r[key]['acc']
        a = 100*np.array([[r[k]['acc'] for k in ('full','base','right','left','down','up')]
                          for r in runs])
        scores[mode] = np.column_stack((a[:,:2], a[:,2:].mean(1)))
        cm = np.sum([r['full']['cm'] for r in runs],axis=0)
        print(mode,a.mean(0).round(2),scores[mode].mean(0).round(2),scores[mode].std(0,ddof=1).round(2),
              'err',cm.sum(1)-cm.diagonal(), 'cpu', np.mean([[r['train_cpu_s'],r['us']]
              for r in runs],0).round(3),'grad',round(max(h[-1] for r in runs for h in r['history']),3),
              'epochs',[r['epoch'] for r in runs])
    for mode in ('free','phase','gabor'):
        d = scores['radial']-scores[mode]
        print('radial minus', mode,d.mean(0).round(2),d.std(0,ddof=1).round(2),(d>0).sum(0))


if __name__ == '__main__':
    summary(sys.argv[1] if len(sys.argv)>1 else 'carriers')
