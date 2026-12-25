"""Verify paired runs and report mean, sample SD and paired differences in pp."""
import json
import numpy as np
from .run import out


def summary(tag):
    runs = json.loads((out/(tag+'.json')).read_text())
    ref = next(iter(runs.values()))
    def design(r):
        return [r[k] for k in ('seed', 'shuffle_seed', 'splits', 'test_seed')]

    def scores(rows):
        return 100*np.array([[r[k]['acc'] for k in ('test','shift')] for r in rows])

    for name, rows in runs.items():
        assert len(rows) == 6 and list(map(design, rows)) == list(map(design, ref))
        for r in rows:
            for k in ('test','shift'):
                m = np.array(r[k]['cm'])
                assert (m.sum(1) == 400).all() and m.trace()/1600 == r[k]['acc']
        a = scores(rows)
        d = a-scores(ref)
        cm = np.sum([r['test']['cm'] for r in rows], axis=0)
        print(tag, name, 'mean', a.mean(0).round(2), 'sd', a.std(0, ddof=1).round(2),
              'cpu s/us', np.mean([[r['train_cpu_s'],r['us']] for r in rows],0).round(3),
              'max grad', round(max(h[-1] for r in rows for h in r['history']), 3),
              'errors', cm.sum(1)-cm.diagonal(), 'angle/arc', cm[1,2]+cm[2,1])
        if rows is not ref:
            print('delta', d.mean(0).round(2), 'sd', d.std(0, ddof=1).round(2),
                  'by init', d[:,0].round(2), 'groups', d[:,0].reshape(2,3).mean(1).round(2))


if __name__ == '__main__':
    for tag in ('cross_a','cross_b','cross_a_common','cross_b_common','center_angles'):
        summary(tag)
