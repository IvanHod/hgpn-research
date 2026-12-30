"""OPENBLAS_NUM_THREADS=1 python -m src.width64_report W (or X)."""
import json
import sys
import numpy as np
from .width64 import controls,wide,seeds,rules
from .expand_report import predict,case,out,save,dataset,mac,audit
from .input_intervals import intervals


def report(split):
    tag = 'width64_'+split
    doc = json.loads((out/(tag+'.json')).read_text())
    old = json.loads((out/('roles_cross_W.json' if split=='W' else 'width64_base.json')).read_text())
    for key in ('safe','splits','shuffle'):
        assert old[key]==doc[key]
    rows = doc['runs']
    assert len(rows)==3*len(wide)
    rows.extend(r for r in old['runs'] if case(r) in controls)
    probes = audit(tag,3*len(controls+wide),doc)
    save(tag+'_audit.json',probes)
    x,y = dataset(doc['splits'])[1]['base']
    hits,models = {},{}
    for w,o,k in controls+wide:
        group = [r for r in rows if case(r)==(w,o,k)]
        assert tuple(r['seed'] for r in group)==seeds
        name = k+str(o or w)
        correct,pr = zip(*(predict(r,x,y) for r in group))
        hits[name] = h = np.stack(correct)
        acc = 100*h.mean(1)
        cost = mac(w,o,k)+22*4*w*o*(k in ('dualchange','outputgain'))
        cm = np.sum([r['full']['cm'] for r in group],0)
        item = dict(acc=acc.mean(),sd=acc.std(ddof=1),by_seed=acc.tolist(),
                    pr=np.mean(pr),pr_seed=pr,features=6*(o or 4*w),
                    params=group[0]['params'],mac=cost,cm=cm.tolist(),
                    mutual=int(cm[1,2]+cm[2,1]),
                    shifts=100*np.mean([r[d]['acc'] for r in group for d in ('left','right','up','down')]))
        for key in ('ce','train_cpu_s','us'):
            item[key] = np.mean([r[key] for r in group])
        if o:
            p = [r for r in probes if case(r)==(w,o,k)]
            assert len(p)==3
            for key in ('remove','reverse'):
                item[key] = 100*np.mean([r[key][1] for r in p])
            item['effective'] = np.mean([r['effective'] for r in p])
        models[name] = item
    paired = {}
    for k in rules:
        a = k+'64'
        for b in [k+'32','single8','single16','mean64','ordered64','set64','dualchange64']:
            if a==b:
                continue
            u,v = hits[a],hits[b]
            d = intervals(u,v,y)
            d['delta'] = (100*(u.mean(1)-v.mean(1))).tolist()
            for key,mask in [('fixed',u & ~v),('lost',v & ~u)]:
                d[key] = [int(mask[:,y==i].sum()) for i in range(4)]
            paired[a+'-'+b] = d
    save(tag+'_summary.json',dict(seeds=seeds,models=models,paired=paired,
         boundary=sum(r['epoch']==40 for r in rows),
         peak=max(max(h[-1] for h in r['history']) for r in rows)))


if __name__=='__main__':
    report(sys.argv[1])
