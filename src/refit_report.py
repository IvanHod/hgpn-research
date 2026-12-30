"""OPENBLAS_NUM_THREADS=1 python -m src.refit_report AC (or AD)."""
import json
import sys
import numpy as np
from . import subspace as s
from .refit_probe import trials,state,composition,ablate
from .span_run import controls,seeds
from .expand_report import predict,case,out,save,dataset,mac
from .input_intervals import intervals
from .run import metrics


def read(name):
    return json.loads((out/(name+'.json')).read_text())


def inspect(row,x,y,val,examples):
    two = row['kind']=='two'
    layers,p = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    def evaluate(inputs):
        batches = [state(layers,p,a,two) for a in np.array_split(inputs,len(inputs)//50)]
        return [np.concatenate(t) for t in zip(*batches)]
    logits,q,start,mid,end = evaluate(x)
    pred = logits.argmax(1)
    assert metrics(y,pred)==row['full']
    ref = evaluate(val)[1]
    item = dict(seed=row['seed'],before=start.mean(),mid=mid.mean(),after=end.mean(),
                gain=(end-start).mean(),rise=(end>start).mean(),
                last_rise=(end>mid).mean(),shift=np.linalg.norm(q-p[2],axis=2).mean(),
                ablation=ablate(layers,p,q,ref,y),
                trials=composition(layers,p,two,examples))
    return pred==y,item


def report(split):
    repeated = split=='AC'
    doc = read('refit_'+split)
    one = read('refit_repeat' if repeated else 'refit_one')
    base = read('span_base' if repeated else 'refit_base')
    for key in ('safe','splits','shuffle'):
        assert one[key]==base[key]==doc[key]
    if repeated:
        old = [r for r in read('span_AC')['runs'] if r['kind']=='geo_unit']
        assert [r['weights'] for r in old]==[r['weights'] for r in one['runs']]
    ds,images,_ = dataset(doc['splits'])
    x,y = images['base']
    examples = list(trials())
    hits,summary,checks,pairs = {},{},{},{}
    for w,o,k in controls+[(8,32,'geo_unit'),(8,32,'two')]:
        name = k if o else k+str(w)
        source = {'geo_unit':one,'two':doc}.get(k,base)
        rows = [r for r in source['runs'] if case(r)==(w,o,k)]
        assert tuple(r['seed'] for r in rows)==seeds
        if source is base:
            ok = [predict(r,x,y)[0] for r in rows]
            cost = mac(w,o,k)+22*4*w*o*(k=='dualchange')
        else:
            ok,checks[name] = zip(*(inspect(r,x,y,ds['val'][0],examples) for r in rows))
            cost = 166976+(k=='two')*4*49*(8*8+2*8*32+32+32*6+32)
        hits[name] = a = np.stack(ok)
        cm = np.sum([r['full']['cm'] for r in rows],0)
        item = dict(params=rows[0]['params'],mac=cost,acc=a.mean(),sd=a.mean(1).std(ddof=1),
                    macro=np.mean([r['full']['macro'] for r in rows]),cm=cm.tolist(),
                    angle_arc=int(cm[1,2]+cm[2,1]),epochs=[r['epoch'] for r in rows],
                    grad_max=max(h[-1] for r in rows for h in r['history']))
        for j in ('ce','train_cpu_s','us'):
            item[j] = np.mean([r[j] for r in rows])
        summary[name] = item
        print(name,item,flush=True)
    u = hits['two']
    for name,v in hits.items():
        if name=='two':
            continue
        d = intervals(u,v,y)
        d['delta'] = (100*(u.mean(1)-v.mean(1))).tolist()
        for key,changed in [('fixed',u&~v),('lost',v&~u)]:
            d[key] = [int(changed[:,y==i].sum()) for i in range(4)]
        pairs[name] = d
    save('refit_'+split+'_summary.json',dict(summary=summary,checks=checks,pairs=pairs))


if __name__=='__main__':
    report(sys.argv[1])
