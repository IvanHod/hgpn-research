import json
import sys
import numpy as np
from .run import out
from .long_steps import MODES, CONFIG


def summary(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    print(info['safe'],max(h[-1] for r in info['runs'] for h in r['history']))
    for mode in MODES:
        scores = {}
        for name in CONFIG:
            rows = sorted([r for r in info['runs'] if r['mode']==mode and r['name']==name],
                          key=lambda r:r['seed'])
            for budget in ('30','60','90'):
                group = [r[budget] for r in rows]
                for r,s in zip(rows,group,strict=True):
                    assert s['epoch']==1+np.argmin([h[2] for h in r['history'][:int(budget)]])
                    for key in ('full','base','right','left','down','up'):
                        cm = np.array(s[key]['cm'])
                        assert cm.sum()==(1600 if key=='full' else info['safe'])
                        assert cm.trace()/cm.sum()==s[key]['acc']
                a = 100*np.array([[s[k]['acc'] for k in ('full','right','left','down','up')]
                                  for s in group])
                scores[name,budget] = np.column_stack((a[:,0],a[:,1:].mean(1)))
            cm = np.sum([s['full']['cm'] for s in group],0)
            print(mode,name, np.array([scores[name,b].mean(0) for b in ('30','60','90')]).round(2).flatten(),
                  'sd',scores[name,'90'].std(0,ddof=1).round(2),'ce rate s us',
                  np.mean([[r['90']['ce'],r['90']['mean_rate'],r['train_cpu_s'],r['90']['us']]
                           for r in rows],0).round(3),'energy',np.mean([s['energy'] for s in group],0).round(2),
                  'errors',cm.sum(1)-cm.diagonal(),[s['epoch'] for s in group])
            if name=='two':
                print('frozen one half',np.mean([[r['frozen'][k]['acc']*100 for k in ('one','half')]
                                                 for r in rows],0).round(2))
        for name in ('one','half'):
            d = scores['two','90']-scores[name,'90']
            print('two minus',name,d.mean(0).round(2),(d>0).sum(0))


if __name__ == '__main__':
    summary(sys.argv[1] if len(sys.argv)>1 else 'long_steps')
