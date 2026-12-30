"""OPENBLAS_NUM_THREADS=1 python -m src.span_report AB (or AC)."""
import json
import sys
import numpy as np
from .span_run import controls,modes,seeds
from . import subspace as s
from .expand_report import predict,case,out,save,dataset,mac
from .input_intervals import intervals
from .run import metrics


def probe(row,x,y):
    mode = row['kind']
    geo = mode.startswith('geo')
    layers,_ = s.setup(row['seed'],geo,mode.endswith('raw'))
    p = list(map(np.asarray,row['weights']))
    logits,(_,q,_,b,_,_,g,jac,before,_,cache,_) = s.forward(layers,p,x)
    pred = logits.argmax(1)
    assert metrics(y,pred)==row['full']

    def altered(bank):
        _,deriv,_ = s.fit_score(bank,g,geo)
        grad = np.einsum('btpo,dtpo->bod',deriv,jac)
        z = p[2]+4*s.sigmoid(p[3])*grad
        return layers[1].features(z).reshape(len(z),-1)@p[-2]+p[-1]

    reverse = altered(b[...,::-1])
    np.testing.assert_allclose(reverse,logits,atol=1e-9,rtol=1e-9)
    swap = altered(b[:,::-1]).argmax(1)
    removed = b.copy()
    removed[:,0,:,0] = 0
    drop = altered(removed).argmax(1)
    updated = s.restrict(layers[1].fields(q)[0])
    after = s.fit_score(b,updated,geo)[0]
    # Hold the adapted template fixed while reversing the four window positions.
    wrong = s.fit_score(b[:,::-1],updated,geo)[0]
    ranks = np.linalg.matrix_rank(b)
    cond = np.linalg.cond(cache[2])
    energy = np.square(updated).sum((1,2))
    return pred==y,dict(seed=row['seed'],min_rank=int(ranks.min()),full_rank=(ranks==8).mean(),
        cond50=np.median(cond),cond_max=cond.max(),before=before.mean(),after=after.mean(),
        rise=(after>before).mean(),wrong=wrong.mean(),tiny=(energy<s.EPS).mean(),
        reverse_max=np.abs(logits-reverse).max(),swap_acc=(swap==y).mean(),
        swap_flip=(pred!=swap).mean(),remove_flip=(pred!=drop).mean())


def report(split):
    tag = 'span_'+split
    doc = json.loads((out/(tag+'.json')).read_text())
    source = 'place_sign_base' if split=='AB' else 'span_base'
    base = json.loads((out/(source+'.json')).read_text())
    for key in ('safe','splits','shuffle'):
        assert base[key]==doc[key]
    x,y = dataset(doc['splits'])[1]['base']
    hits,summary,checks,pairs = {},{},{},{}
    for w,o,k in controls+[(8,32,m) for m in modes]:
        rows = [r for r in (doc if k in modes else base)['runs'] if case(r)==(w,o,k)]
        assert tuple(r['seed'] for r in rows)==seeds
        name = k if o else k+str(w)
        if k in modes:
            ok,checks[name] = zip(*(probe(r,x,y) for r in rows))
            cost = 4*49*(8*6+8*8+2*8*32+32+32*6)+32*6*4
        else:
            ok = [predict(r,x,y)[0] for r in rows]
            cost = mac(w,o,k)+22*4*w*o*(k=='dualchange')
        hits[name] = a = np.stack(ok)
        cm = np.sum([r['full']['cm'] for r in rows],0)
        item = dict(params=rows[0]['params'],mac=cost,acc=a.mean(),sd=a.mean(1).std(ddof=1),
                    macro=np.mean([r['full']['macro'] for r in rows]),cm=cm.tolist(),
                    angle_arc=int(cm[1,2]+cm[2,1]),epochs=[r['epoch'] for r in rows],
                    grad_max=max(h[-1] for r in rows for h in r['history']))
        for j in ('ce','train_cpu_s','us'):
            item[j] = np.mean([r[j] for r in rows])
        summary[name] = item
        print(name,*(round(v,5) for v in item.values() if np.isscalar(v)),flush=True)
    for k in modes:
        for name,v in hits.items():
            if name==k:
                continue
            u = hits[k]
            d = intervals(u,v,y)
            d['delta'] = (100*(u.mean(1)-v.mean(1))).tolist()
            for key,changed in [('fixed',u&~v),('lost',v&~u)]:
                d[key] = [int(changed[:,y==i].sum()) for i in range(4)]
            pairs[k+'-'+name] = d
    save(tag+'_summary.json',dict(controls=source,summary=summary,checks=checks,pairs=pairs))


if __name__=='__main__':
    report(sys.argv[1])
