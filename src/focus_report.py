"""OPENBLAS_NUM_THREADS=1 python -m src.focus_report focus [or focus_check]."""
import sys
import json
import numpy as np
from .magnitude import controls,variants,extended
from .interaction_audit import audit
from .run import out,save
from .width_report import mac


def case(r):
    return r['width'],r['outputs'],r['kind']


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    rows = doc['runs']
    mag = tag.startswith('mag')
    grid = controls+variants+(extended if mag else [])
    if tag=='mag':
        old = json.loads((out/'focus_check.json').read_text())
        for j in ('shuffle','splits','safe'):
            assert doc[j]==old[j]
        rows.extend(old['runs'])
    if tag=='focus':
        old = json.loads((out/'wide_check.json').read_text())
        for j in ('shuffle','splits','safe'):
            assert doc[j]==old[j]
        rows.extend(r for r in old['runs'] if case(r) in controls)
    probes = audit(tag,3*len(grid),doc)
    save(tag+'_audit.json',probes)
    print('W mode params MAC acc SD shift CE train_s us angle_arc H effective top top95 reverse remove')
    for w,o,k in grid:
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
        base = k.removeprefix('unit_').removeprefix('mag_')
        cost = mac(w,o,base)+24*w*o*(k!=base)+4*w*o*k.startswith('mag_')
        print(w,k,g[0]['params'],cost,*np.round(stats,3))
    for k in ('set','ordered'):
        def acc(mode):
            return np.array([r['full']['acc'] for r in rows if r['kind']==mode])
        if mag:
            p = [r for r in probes if r['kind']=='mag_'+k]
            gamma = np.array([r['gamma'] for r in p])
            print(k,'vs unit',100*(acc('mag_'+k)-acc('unit_'+k)),
                  'vs raw',100*(acc('mag_'+k)-acc(k)),
                  'positive',int((gamma>0).sum()),'off',
                  100*np.mean([r['without_gamma']['acc'] for r in p]))
        else:
            print(k,'delta',100*(acc('unit_'+k)-acc(k)))
    for k in ['mean']+[v[2] for v in variants+(extended if mag else [])]:
        p = [r for r in probes if r['kind']==k]
        print(k,max(r['perm_max'] for r in p),[round(r['pair_norm'],4) for r in p])
    print('boundary',sum(r['epoch']==40 for r in rows),
          'peak',max(max(h[-1] for h in r['history']) for r in rows))


if __name__=='__main__':
    report(sys.argv[1])
