"""Paired cut minus atan2, matching initialization within each training set."""
import json
import numpy as np
from .run import out


def main():
    panel = json.loads((out/'selection.json').read_text())
    rows = panel['runs']
    print(panel['safe'], sum(r['epochs']['a'] != r['epochs']['b'] for r in rows),
          np.mean([r['train_cpu_s'] for r in rows]), max(h[-1] for r in rows for h in r['history']))
    for t in 'ab':
        for policy in ('a','b','last'):
            pairs = []
            for mode in ('free','free_cut'):
                group = sorted((r for r in rows if r['train']==t and r['mode']==mode),
                               key=lambda r:r['seed'])
                assert [r['seed'] for r in group] == [11,22,33,44,55,66]
                scores = [r['scores'][str(r['epochs'][policy])] for r in group]
                pairs.append(100*np.array([[s[k]['acc'] for k in
                                           ('full','base','right','left','down','up')] for s in scores]))
                if policy == 'last':
                    cm = np.sum([s['full']['cm'] for s in scores], axis=0)
                    print(mode, cm[1,2]+cm[2,1], cm.sum()-cm.trace())
            a, b = pairs
            d = b-a
            print(t, policy, a[:,0].mean().round(2), b[:,0].mean().round(2),
                  d.mean(0).round(2), d.std(0, ddof=1).round(2))


if __name__ == '__main__':
    main()
