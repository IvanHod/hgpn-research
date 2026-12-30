"""OPENBLAS_NUM_THREADS=1 python -m src.role_report V (or W)."""
import json
import sys
import numpy as np
from .role_cross import early,fresh,original,common
from .expand_report import predict,case,out,save,dataset,mac,audit
from .input_intervals import intervals


def report(split):
    tag = 'roles_cross_'+split
    prior = {'V':['window_gain_base','window_gain_check','roles'],
             'W':['roles_base','roles_check']}[split]
    doc = json.loads((out/(tag+'.json')).read_text())
    rows = doc['runs']
    assert len(rows)==27
    for source in prior+['roles_map_'+split]:
        old = json.loads((out/(source+'.json')).read_text())
        for key in ('safe','splits','shuffle'):
            assert old[key]==doc[key]
        rows.extend(r for r in old['runs'] if case(r) in original+common)
    seeds = early+fresh
    groups = {}
    for w,o,k in original+common:
        group = sorted((r for r in rows if case(r)==(w,o,k)),key=lambda r:r['seed'])
        assert tuple(r['seed'] for r in group)==seeds
        groups[k if o else k+str(w)] = group
    probes = audit(tag,66,doc)
    save(tag+'_audit.json',probes)
    x,y = dataset(doc['splits'])[1]['base']
    hits,summary = {},{}
    for name,group in groups.items():
        w,o,k = case(group[0])
        hits[name] = h = np.stack([predict(r,x,y)[0] for r in group])
        acc = 100*h.mean(1)
        cost = mac(w,o,k)+(22*4*w*o if k not in ('set','ordered','mean') else 0)
        cm = np.sum([r['full']['cm'] for r in group],0)
        item = dict(acc=acc.mean(),sd=acc.std(ddof=1),by_seed=acc.tolist(),
                    params=group[0]['params'],mac=cost,cm=cm.tolist(),
                    mutual=int(cm[1,2]+cm[2,1]),
                    shifts=100*np.mean([r[d]['acc'] for r in group for d in ('left','right','up','down')]))
        for key in ('ce','train_cpu_s','us'):
            item[key] = np.mean([r[key] for r in group])
        if o:
            p = [r for r in probes if case(r)==(w,o,k)]
            for key in ('remove','reverse'):
                item[key] = 100*np.mean([r[key][1] for r in p])
            if 'initial' in p[0]:
                item['initial'] = 100*np.mean([r['initial']['acc'] for r in p])
            if 'shift_flip' in p[0]:
                for key in ('shift_flip','shift_response'):
                    item[key] = np.mean([r[key] for r in p])
        summary[name] = item
    paired = {}
    for a,b in [('learnrole','fixedrole'),('learnmap','fixedmap'),
                ('learnmap','learnrole'),('fixedmap','fixedrole')]+[
                    (a,b) for a in ('learnrole','learnmap')
                    for b in ('single8','single16','mean','set','ordered','dualchange','outputgain')]:
        u,v = hits[a],hits[b]
        d = intervals(u,v,y)
        d['delta'] = (100*(u.mean(1)-v.mean(1))).tolist()
        for key,mask in [('fixed',u & ~v),('lost',v & ~u)]:
            d[key] = [int(mask[:,y==i].sum()) for i in range(4)]
        paired[a+'-'+b] = d
    save(tag+'_summary.json',dict(seeds=seeds,models=summary,paired=paired,
         boundary=sum(r['epoch']==40 for r in rows),
         peak=max(max(h[-1] for h in r['history']) for r in rows)))


if __name__=='__main__':
    report(sys.argv[1])
