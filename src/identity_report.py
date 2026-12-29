"""OPENBLAS_NUM_THREADS=1 python -m src.identity_report identity [or identity_check]."""
import json
import sys
import numpy as np
from . import interactions as m
from .identity import controls
from .compare import dataset
from .focus_report import audit,case,mac,out,save
from .run import metrics


def read(tag):
    return json.loads((out/(tag+'.json')).read_text())


def report(tag):
    doc = read(tag)
    sources = ('expand_check','identity_slot') if tag=='identity' else ('identity_base',)
    grid = controls+[(8,32,'slot'),(8,32,'intrinsic')]
    if tag.startswith('template'):
        from .template_scores import baseline,variants
        grid = baseline+variants
        sources = ('identity_base','identity_check') if tag=='template' else ('template_base',)
    delta = tag.startswith('delta')
    if delta:
        from .delta_scores import controls as prior,new
        grid = prior+new
        sources = ('template_base','template_check') if tag=='delta' else ('delta_base',)
    dual = tag.startswith('dualchange')
    if dual:
        from .dualchange import baseline,variants
        grid = baseline+variants
        sources = ('delta_base','delta_check') if tag=='dualchange' else ('dualchange_base',)
    for name in sources:
        old = read(name)
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        doc['runs'].extend(r for r in old['runs'] if case(r) in grid)
    probes = audit(tag,len(grid)*3,doc)
    save(tag+'_audit.json',probes)
    x,y = dataset(doc['splits'])[1]['base']
    summary,hits,ablation = [],{},[]
    for w,o,k in grid:
        group = [r for r in doc['runs'] if case(r)==(w,o,k)]
        assert [r['seed'] for r in group]==[77,88,99]
        name = k if o else k+str(w)
        correct = []
        for row in group:
            layers = m.setup(row['seed'],w,o,k)[0]
            p = list(map(np.asarray,row['weights']))
            logits,(_,_,_,cache) = m.forward(layers,p,x)
            pred = logits.argmax(1)
            assert metrics(y,pred)==row['full']
            correct.append(pred==y)
            if dual and k in ('dualchange','dualstate'):
                r,(beta,q) = cache[2],cache[4]
                # Express both fitted rules in the same change/template basis.
                raw = beta.copy()
                raw[:,14:] += beta[:,6:14]
                err = np.abs(m.aggregate(r,(m.state_weights(raw),q))[0]-cache[5]).max()
                assert err < 1e-10
                item = dict(seed=row['seed'],kind=k,rewrite_error=err)
                for label,sl in [('no_change',slice(6,14)),('no_base',slice(14,22)),
                                 ('no_projection_score',slice(0,6)),('neither',slice(6,22))]:
                    b = raw.copy()
                    b[:,sl] = 0
                    corr,weights = m.aggregate(r,(m.state_weights(b),q))
                    z = p[2]+1.2*m.sigmoid(p[3])*corr
                    alt = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
                    item[label] = dict(metrics(y,alt),flip=(alt!=pred).mean(),
                                       tv=.5*np.abs(weights-cache[-1]).sum(1).mean())
                ablation.append(item)
            elif delta and k=='delta':
                r,(beta,q) = cache[2],cache[4]
                item = dict(seed=row['seed'])
                for label,sl in [('all_changes',slice(6,None)),('amplitude_phase',slice(6,9)),
                                 ('envelope',slice(9,11)),('frequency',slice(11,12)),
                                 ('orientation',slice(12,14)),('projection_score',slice(0,6))]:
                    b = beta.copy()
                    b[:,sl] = 0
                    corr,weights = m.aggregate(r,(b,q))
                    z = p[2]+1.2*m.sigmoid(p[3])*corr
                    alt = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
                    item[label] = dict(metrics(y,alt),flip=(alt!=pred).mean(),
                                       tv=.5*np.abs(weights-cache[-1]).sum(1).mean())
                ablation.append(item)
            elif tag.startswith('template') and layers[-1].intrinsic:
                r,(beta,q) = cache[2],cache[4]
                item = dict(seed=row['seed'],kind=k)
                if k=='template':
                    # A trained template offset is constant per channel at inference.
                    offsets = beta[:,6:]@m.descriptor(p[0]).T
                    static = np.hstack((beta[:,:6],offsets))
                    err = np.abs(m.aggregate(r,static)[0]-cache[5]).max()
                    assert err < 1e-10
                    item['ordered_error'] = err
                    adapted = m.h.adapt(layers[0],p[0],p[1],m.split(x).reshape(-1,49))[0]
                    alternate = adapted.reshape(q.shape)
                else:
                    alternate = np.tile(p[0],(len(x),4,1))
                corr,weights = m.aggregate(r,(beta,alternate))
                z = p[2]+1.2*m.sigmoid(p[3])*corr
                alt = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
                item.update(swapped=metrics(y,alt),flip=(alt!=pred).mean(),
                            tv=.5*np.abs(weights-cache[-1]).sum(1).mean())
                ablation.append(item)
            elif k=='intrinsic' and not (delta or dual):
                r,(beta,q) = cache[2],cache[4]
                item = dict(seed=row['seed'])
                for key,sl in [('no_descriptor',slice(6,None)),('no_projection_score',slice(0,6)),
                               ('mismatch',slice(0,0))]:
                    b = beta.copy()
                    b[:,sl] = 0
                    coords = q[:,::-1] if key=='mismatch' else q
                    corr = m.aggregate(r,(b,coords))[0]
                    z = p[2]+1.2*m.sigmoid(p[3])*corr
                    alt = (layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
                    item[key] = metrics(y,alt)
                ablation.append(item)
        hits[name] = h = np.stack(correct)
        a = 100*h.mean(1)
        cm = np.sum([r['full']['cm'] for r in group],0)
        cost = mac(w,o,k)+4*w*o*{'dualchange':22,'dualstate':22,'delta':14,'intrinsic':14,'template':14,'descriptor':8}.get(k,0)
        item = dict(model=name,params=group[0]['params'],mac=cost,acc=a.mean(),sd=a.std(ddof=1),
                    shifts=100*np.mean([r[d]['acc'] for r in group for d in ('left','right','up','down')]),
                    angle_arc=int(cm[1,2]+cm[2,1]),errors=(cm.sum(1)-cm.diagonal()).tolist())
        for j in ('ce','train_cpu_s','us'):
            item[j] = np.mean([r[j] for r in group])
        if o:
            g = [r for r in probes if r['kind']==k]
            for j in ('reverse','remove'):
                item[j] = 100*np.mean([r[j][1] for r in g])
            item['effective'] = np.mean([r['effective'] for r in g])
        print(name,a.round(3),item['errors'])
        paired = k=='delta' or (not delta and k in ('slot','intrinsic','template','descriptor'))
        if (k in ('dualchange','dualstate') if dual else paired):
            for control,ref in hits.items():
                if control==name:
                    continue
                fixed = np.bincount(y,weights=(h & ~ref).sum(0),minlength=4).astype(int)
                lost = np.bincount(y,weights=(ref & ~h).sum(0),minlength=4).astype(int)
                diff_pp = 100*(h.mean(1)-ref.mean(1))
                item['vs_'+control] = dict(delta_pp=diff_pp.tolist(),fixed=fixed.tolist(),lost=lost.tolist())
                print('vs',control,diff_pp.round(3),fixed,lost)
        summary.append(item)
    if tag.startswith('template'):
        for k in ('intrinsic','template','descriptor'):
            g = [r for r in ablation if r['kind']==k]
            print(k,'swapped, flip, TV',np.mean([[r['swapped']['acc'],r['flip'],r['tv']] for r in g],0))
    if delta:
        for key in ablation[0]:
            if key!='seed':
                print(key,'accuracy, flip, TV',np.mean([[r[key]['acc'],r[key]['flip'],r[key]['tv']] for r in ablation],0))
    if dual:
        for kind in ('dualchange','dualstate'):
            g = [r for r in ablation if r['kind']==kind]
            for key in ('no_change','no_base','no_projection_score','neither'):
                print(kind,key,np.mean([[r[key]['acc'],r[key]['flip'],r[key]['tv']] for r in g],0))
    for key in (() if dual or delta or tag.startswith('template') else ('no_descriptor','no_projection_score','mismatch')):
        print(key,100*np.mean([r[key]['acc'] for r in ablation]))
    print('boundary',sum(r['epoch']==40 for r in doc['runs']),
          'peak',max(max(h[-1] for h in r['history']) for r in doc['runs']))
    save(tag+'_summary.json',summary)
    save(tag+'_ablate.json',ablation)


if __name__=='__main__':
    report(sys.argv[1])
