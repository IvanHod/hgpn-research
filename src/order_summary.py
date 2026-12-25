"""Summarize cycle 3 runs, checking the stored confusion matrices."""
import json
import numpy as np
from .run import out


def main():
    for tag in ('orders', 'origin', 'branch'):
        for name, runs in json.loads((out/(tag+'.json')).read_text()).items():
            for r in runs:
                for key in ('test', 'shift'):
                    cm = np.array(r[key]['cm'])
                    assert (cm.sum(1) == 400).all()
                    assert cm.trace()/1600 == r[key]['acc']
            cm = np.sum([r['test']['cm'] for r in runs], axis=0)
            acc = np.array([[r[k]['acc'] for k in ('test','shift')] for r in runs])*100
            print(tag, name, acc.mean(0).round(2), acc.std(0, ddof=1).round(2),
                  'train s, us', np.mean([[r['train_cpu_s'], r['us']] for r in runs],0).round(3),
                  'max grad', round(max(h[-1] for r in runs for h in r['history']),3),
                  'angle-arc', cm[1,2]+cm[2,1], 'errors', cm.sum()-cm.trace())


if __name__ == '__main__':
    main()
