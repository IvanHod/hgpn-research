"""OPENBLAS_NUM_THREADS=1 python -m src.focus_report focus [or focus_check]."""
import sys
import json
import numpy as np
from .concentration import controls,variants
from .interaction_audit import audit
from .run import out,save
from .width_report import mac


def case(r):
    return r['width'],r['outputs'],r['kind']


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    rows = doc['runs']
    if tag=='focus':
        old = json.loads((out/'wide_check.json').read_text())
        for j in ('shuffle','splits','safe'):
            assert doc[j]==old[j]
        rows.extend(r for r in old['runs'] if case(r) in controls)
    probes = audit(tag,24,doc)
    save(tag+'_audit.json',probes)
    print('W mode params MAC acc SD shift CE train_s us angle_arc H effective top top95 reverse remove')
    for w,o,k in controls+variants:
        g = [r for r in rows if case(r)==(w,o,k)]
        assert [r['seed'] for r in g]==[77,88,99]
        a = np.array([100*r['full']['acc'] for r in g])
        cm = np.sum([r['full']['cm'] for r in g],0)
        stats = [a.mean(),a.std(ddof=1),100*np.mean([r[d]['acc'] for r in g
                                                 for d in ('left','right','up','down')])]
        stats += [np.mean([r[j] for r in g]) for j in ('ce','train_cpu_s','us')]
        stats += [cm[1,2]+cm[2,1]]
        if o:
            p = [r for r in probes if r['kind']==k]
            stats += [np.mean([r[j] for r in p]) for j in ('entropy','effective','top','top95')]
            stats += [100*np.mean([r[j][1] for r in p]) for j in ('reverse','remove')]
        cost = mac(w,o,k.removeprefix('unit_'))+24*w*o*k.startswith('unit_')
        print(w,k,g[0]['params'],cost,*np.round(stats,3))
    for k in ('set','ordered'):
        def acc(mode):
            return np.array([r['full']['acc'] for r in rows if r['kind']==mode])
        print(k,'delta',100*(acc('unit_'+k)-acc(k)))
    for k in ('mean','unit_set','unit_ordered'):
        p = [r for r in probes if r['kind']==k]
        print(k,max(r['perm_max'] for r in p),[round(r['pair_norm'],4) for r in p])
    print('boundary',sum(r['epoch']==40 for r in rows),
          'peak',max(max(h[-1] for h in r['history']) for r in rows))


if __name__=='__main__':
    report(sys.argv[1])
