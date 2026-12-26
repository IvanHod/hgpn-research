import json
import sys
import numpy as np
from .envelopes import MODES
from .run import out


def summary(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    print(info['safe'],max(h[-1] for r in info['runs'] for h in r['history']))
    scores = {}
    for mode in MODES:
        runs = sorted([r for r in info['runs'] if r['mode']==mode],key=lambda r:r['seed'])
        for budget in ('40','80'):
            group = [r[budget] for r in runs]
            for r,row in zip(runs,group,strict=True):
                assert row['epoch']==1+np.argmin([h[2] for h in r['history'][:int(budget)]])
                for k in ('full','base','right','left','down','up'):
                    cm = np.array(row[k]['cm'])
                    assert cm.sum()==(1600 if k=='full' else info['safe'])
                    assert cm.trace()/cm.sum()==row[k]['acc']
            a = 100*np.array([[row[k]['acc'] for k in ('full','base','right','left','down','up')]
                              for row in group])
            scores[mode,budget] = np.column_stack((a[:,0],a[:,2:].mean(1)))
        cm = np.sum([row['full']['cm'] for row in group],axis=0)
        s = scores[mode,'80']
        print(mode,scores[mode,'40'].mean(0).round(2),s.mean(0).round(2),s.std(0,ddof=1).round(2),
              a.mean(0)[1:].round(2),cm.sum(1)-cm.diagonal(),
              np.mean([[r['train_cpu_s'],r['us']] for r in runs],0).round(3),
              [row['epoch'] for row in group])
    for m,n in [('gabor','free'),('ring','phase'),('ring','gabor'),('gabor_center','gabor'),
                ('ring_center','ring'),('ring_center','gabor_center')]:
        d = scores[m,'80']-scores[n,'80']
        print(m,n,d.mean(0).round(2),d.std(0,ddof=1).round(2),(d>0).sum(0))


    interaction = ((scores['ring_center','80']-scores['ring','80'])
                   -(scores['gabor_center','80']-scores['gabor','80']))
    print('interaction',interaction.mean(0).round(2),interaction.std(0,ddof=1).round(2),
          (interaction>0).sum(0))


if __name__ == '__main__':
    summary(sys.argv[1] if len(sys.argv)>1 else 'envelopes')
