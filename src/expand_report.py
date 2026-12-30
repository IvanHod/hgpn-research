"""OPENBLAS_NUM_THREADS=1 python -m src.expand_report expand [or expand_check]."""
import json
import sys
import numpy as np
from . import interactions as m
from .compare import dataset
from . import expand_outputs,expand_inputs
from .focus_report import case,mac,out,save,audit
from .run import metrics


def predict(row,x,y):
    w,o,k = case(row)
    layers = m.setup(row['seed'],w,o,k)[0]
    z,(_,_,f,_) = m.forward(layers,list(map(np.asarray,row['weights'])),x)
    pred = z.argmax(1)
    assert metrics(y,pred)==row['full']
    f -= f.mean(0)
    # Participation ratio of the feature correlation matrix.
    f /= np.maximum(np.linalg.norm(f,axis=0),1e-12)
    gram = f.T@f
    return pred==y,np.trace(gram)**2/np.square(gram).sum()


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    rows = doc['runs']
    roles = tag.startswith('roles')
    gains = roles or tag.startswith('window_gain')
    windows = gains or tag.startswith('window_mass')
    inputs = tag.startswith('expand_inputs') or windows
    seeds = [77,88,99]
    if roles:
        from .window_roles import controls,variants,fresh
        new = variants
        sources = ('window_gain_base','window_gain_check') if tag=='roles' else ('roles_base',)
        if tag=='roles_check':
            seeds = list(fresh)
    elif gains:
        from .window_gain import controls,variants
        new = variants
        sources = ('window_mass_base','window_mass_check') if tag=='window_gain' else ('window_gain_base',)
    elif windows:
        from .window_mass import baseline,local
        controls,new = baseline,local
        sources = ('expand_inputs_base','expand_inputs_check') if tag=='window_mass' else ('window_mass_base',)
    elif inputs:
        controls,new = expand_inputs.controls,expand_inputs.variants
        sources = ('dualchange_base','dualchange_check') if tag=='expand_inputs' else ('expand_inputs_base',)
    else:
        controls,new = expand_outputs.controls,expand_outputs.new
        sources = ('paired_heads_check',) if tag=='expand' else ()
    for source in sources:
        old = json.loads((out/(source+'.json')).read_text())
        for key in ('safe','splits','shuffle'):
            assert old[key]==doc[key]
        rows.extend(r for r in old['runs'] if case(r) in controls)
    probes = audit(tag,3*len(controls+new),doc)
    save(tag+'_audit.json',probes)
    x,y = dataset(doc['splits'])[1]['base']
    right,summary = {},[]
    expanded = sorted(new,key=lambda t:(t[2]=='dualchange',t[2]!='mean'))
    for w,o,k in controls+expanded:
        group = [r for r in rows if case(r)==(w,o,k)]
        assert [r['seed'] for r in group]==seeds
        correct,rank = zip(*(predict(r,x,y) for r in group))
        right[w,o,k] = hits = np.stack(correct)
        a = 100*hits.mean(1)
        cost = mac(w,o,k)+24*w*o*{'phasehead':2,'phasefreq':3}.get(k,0)
        if k in ('dualchange','windowmass','sharedgain','outputgain','halfrole','fixedrole','learnrole'):
            cost += 22*4*w*o
        cm = np.sum([r['full']['cm'] for r in group],0)
        item = dict(model=k+str(w if inputs else o or w),params=group[0]['params'],mac=cost,
                    acc=a.mean(),sd=a.std(ddof=1),pr=np.mean(rank),pr_seed=rank,
                    shifts=100*np.mean([r[d]['acc'] for r in group for d in ('left','right','up','down')]),
                    angle_arc=int(cm[1,2]+cm[2,1]),errors=(cm.sum(1)-cm.diagonal()).tolist())
        for j in ('ce','train_cpu_s','us'):
            item[j] = np.mean([r[j] for r in group])
        if o:
            p = [r for r in probes if case(r)==(w,o,k)]
            assert len(p)==3
            for j in ('reverse','remove'):
                item[j] = 100*np.mean([r[j][1] for r in p])
            if inputs:
                item['effective'] = np.mean([r['effective'] for r in p])
            if k in ('sharedgain','outputgain','halfrole','fixedrole','learnrole'):
                item['alpha'] = [np.mean(r['alpha']) for r in p]
                item['alpha_sd'] = [np.std(r['alpha']) for r in p]
                item['max_mass'] = np.mean([r['max_mass'] for r in p])
                for key in ('average','equal','global_competition','nonnegative','reversed_gain'):
                    item[key] = 100*np.mean([r[key]['acc'] for r in p])
            if windows and not gains and k in ('dualchange','windowmass'):
                for key in ('max_mass','mass95','global_peak','flip'):
                    item[key] = np.mean([r[key] for r in p])
                item['swapped'] = 100*np.mean([r['swapped']['acc'] for r in p])
                print('peak, p95, implicit global peak, swapped',item['max_mass'],item['mass95'],
                      item['global_peak'],item['swapped'])
        print(item['model'],np.round(a,3),round(item['pr'],2),item['errors'])
        if (w,o,k) in new:
            narrow = (8,32,k) if inputs else (8,16,k)
            refs = [narrow,(8,0,'single'),(16,0,'single'),(w,32,'mean')]
            if windows:
                narrow = (w,32,'dualchange')
                refs = [narrow,(8,0,'single'),(16,0,'single')]+[(w,32,j) for j in ('mean','set','ordered')]
            if gains:
                refs.append((w,32,'windowmass'))
                if k=='outputgain':
                    refs.append((w,32,'sharedgain'))
            if roles:
                refs.extend([(w,32,'sharedgain'),(w,32,'outputgain')])
                if k!='halfrole':
                    refs.append((w,32,'halfrole'))
                if k=='learnrole':
                    refs.append((w,32,'fixedrole'))
            if inputs and k=='dualchange':
                refs.extend([(16,32,'set'),(16,32,'ordered')])
            for base in refs:
                if base==(w,o,k):
                    continue
                ref = right[base]
                fixed = np.bincount(y,weights=(hits & ~ref).sum(0),minlength=4).astype(int)
                lost = np.bincount(y,weights=(ref & ~hits).sum(0),minlength=4).astype(int)
                delta = 100*(hits.mean(1)-ref.mean(1))
                key = 'vs_'+base[2]+str(base[0] if inputs else base[1] or base[0])
                item[key] = dict(delta_pp=delta.tolist(),fixed=fixed.tolist(),lost=lost.tolist())
                if roles or base==narrow or (gains and base[2] in ('windowmass','sharedgain')):
                    print(key,delta.round(3),fixed,lost)
                    if windows:
                        from .input_intervals import intervals
                        item[key].update(intervals(hits,ref,y))
                        print('conditional interval',item[key]['percentile95'])
        summary.append(item)
    print('boundary',sum(r['epoch']==40 for r in rows),
          'peak',max(max(h[-1] for h in r['history']) for r in rows))
    save(tag+'_summary.json',summary)


if __name__=='__main__':
    report(sys.argv[1])
