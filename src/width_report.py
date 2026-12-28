"""OPENBLAS_NUM_THREADS=1 python -m src.width_report wide [or wide_check]."""
import json
import sys
from collections import defaultdict
import numpy as np
from .interaction_audit import audit
from .run import save, out
from .widths import grid


def mac(w,o,k):
    if not o:
        return 1272*w
    return 1176*w+1200*w*o+24*o+24*w*o*(k in ('ordered','set'))


def report(tag):
    check = tag == 'wide_check'
    rows = json.loads((out/(tag+'.json')).read_text())['runs']
    probes = audit(tag,3*len(grid(check)))
    save(tag+'_audit.json',probes)
    if not check:
        old = json.loads((out/'direct.json').read_text())['runs']
        rows.extend(r for r in old if r['width']==8 or r['kind']=='single')
    groups = defaultdict(list)
    for r in rows:
        groups[r['width'],r['outputs'],r['kind']].append(r)
    assert set(groups)==set(grid(True))
    print('W O mode params MAC acc SD shift CE train_s us angle_arc flips% removal% no_beta%')
    for w,o,k in grid(True):
        g = groups[w,o,k]
        assert [r['seed'] for r in g]==([77,88,99] if check else [11,22,33])
        a = np.array([100*r['full']['acc'] for r in g])
        cm = np.sum([r['full']['cm'] for r in g],0)
        shifts = [100*r[d]['acc'] for r in g for d in ('left','right','up','down')]
        stats = [a.mean(),a.std(ddof=1),np.mean(shifts)]
        stats += [np.mean([r[j] for r in g]) for j in ('ce','train_cpu_s','us')]
        stats += [cm[1,2]+cm[2,1]]
        if o:
            stats += [100*np.mean([r['reverse'][1] for r in g]),
                      100*np.mean([v[1] for r in g for v in r['removal']])]
            ab = [100*r['without_beta']['acc'] for r in probes
                  if (r['width'],r['outputs'],r['kind'])==(w,o,'ordered')]
            if k=='ordered' and ab:
                stats.append(np.mean(ab))
        print(w,o,k,g[0]['params'],mac(w,o,k),*np.round(stats,3))
    print('boundary',sum(r['epoch']==40 for r in rows),
          'peak',max(max(h[-1] for h in r['history']) for r in rows))
    for k in ('mean','slot','set','ordered'):
        g = [r for r in probes if r['kind']==k]
        print(k,max(r['perm_max'] for r in g),min(r['pair_norm'] for r in g),
              max(r['pair_norm'] for r in g))


if __name__=='__main__':
    report(sys.argv[1])
