"""OPENBLAS_NUM_THREADS=1 python -m src.shared_report shared [or shared_check]."""
import sys
import json
import numpy as np
from .contrast import cases as contrast_cases
from .diagonal import new as diagonal_cases
from .interactions import AXES,PAIRS
from .paired_heads import cases as pair_cases
from .coordinate import cases as coord_cases
from .specialize import cases as head_cases,SPECIAL
from .joint import new
from .support import cases as support_cases
from .shared_gamma import grid,shared
from .spread import controls,variants
from .focus_report import case,mac,out,save,audit


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    rows = doc['runs']
    spread = tag.startswith('spread')
    cases = controls+variants if spread else grid+shared
    support = tag.startswith(('support','joint'))
    if support:
        cases = support_cases
    if tag.startswith('joint'):
        cases = support_cases+new
    contrast = tag.startswith('contrast')
    if contrast:
        cases = contrast_cases
    diagonal = tag.startswith('diagonal')
    if diagonal:
        cases = contrast_cases+diagonal_cases
    coord = tag.startswith('coord')
    if coord:
        cases = coord_cases
    heads = tag.startswith('heads')
    if heads:
        cases = head_cases
    paired = tag.startswith('paired_heads')
    if paired:
        cases = pair_cases
    if tag=='paired_heads':
        old = json.loads((out/'heads_check.json').read_text())
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        rows.extend(r for r in old['runs'] if case(r) in cases)
    if tag=='heads':
        old = json.loads((out/'coord_check.json').read_text())
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        rows.extend(r for r in old['runs'] if case(r) in cases)
    if tag=='coord':
        old = json.loads((out/'diagonal_check.json').read_text())
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        rows.extend(r for r in old['runs'] if case(r) in cases)
    if tag=='diagonal':
        old = json.loads((out/'contrast_check.json').read_text())
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        rows.extend(old['runs'])
    if tag=='contrast':
        old = json.loads((out/'joint_check.json').read_text())
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        rows.extend(r for r in old['runs'] if case(r) in cases)
    if tag=='joint':
        old = json.loads((out/'support_check.json').read_text())
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        rows.extend(old['runs'])
    if tag=='support':
        old = json.loads((out/'spread_check.json').read_text())
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        rows.extend(r for r in old['runs'] if case(r) in cases)
    if tag=='spread':
        old = json.loads((out/'shared_check.json').read_text())
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        rows.extend(r for r in old['runs'] if case(r) in controls)
    if tag=='shared':
        old = json.loads((out/'mag_check.json').read_text())
        for key in ('splits','safe','shuffle'):
            assert old[key]==doc[key]
        rows.extend(old['runs'])
    probes = audit(tag,3*len(cases),doc)
    save(tag+'_audit.json',probes)
    summary = []
    accuracy = {}
    for w,o,k in cases:
        g = [r for r in rows if case(r)==(w,o,k)]
        assert [r['seed'] for r in g]==[77,88,99]
        a = np.array([100*r['full']['acc'] for r in g])
        accuracy[k] = a
        cm = np.sum([r['full']['cm'] for r in g],0)
        base = k.split('_')[-1]
        cost = mac(w,o,base)+24*w*o*(k!=base)+4*w*o*k.startswith(('mag_','shared_'))
        if k.startswith('spread_'):
            cost = mac(w,o,base)+24*w*o+6*o
        if k in ('within_set','between_set'):
            cost = mac(w,o,base)+24*w*o+6*o+(24*w*o if k=='within_set' else 24*o)
        if k in ('tied_set','dual_set','pooled_set'):
            # Two component calls, each computes its own local means for grouped models.
            cost = mac(w,o,base)+12*o+(48*w*o if k=='pooled_set' else 72*w*o+24*o)
        component = k.split('_')[0]
        if component in AXES:
            cost = mac(w,o,base)+len(AXES[component])*(28*w*o+6*o)
        if k in ('fullcoord','diagstart'):
            cost = mac(w,o,'mean')+144*w*o
        if k in SPECIAL:
            cost = mac(w,o,'mean')+48*w*o
        if k in PAIRS:
            cost = mac(w,o,'mean')+72*w*o
        model = k if o else 'single '+str(w)
        item = dict(model=model,params=g[0]['params'],mac=cost,acc=a.mean(),sd=a.std(ddof=1),
                    shifts=100*np.mean([r[d]['acc'] for r in g for d in ('left','right','up','down')]),
                    angle_arc=int(cm[1,2]+cm[2,1]))
        for j in ('ce','train_cpu_s','us'):
            item[j] = np.mean([r[j] for r in g])
        if o:
            p = [r for r in probes if r['kind']==k]
            for j in ('entropy','effective','top'):
                item[j] = np.mean([r[j] for r in p])
            for j in ('reverse','remove'):
                item[j] = 100*np.mean([r[j][1] for r in p])
            if 'tv' in p[0]:
                item['tv'] = np.mean([r['tv'] for r in p])
                item['collapsed'] = 100*np.mean([r['mean_weights']['acc'] for r in p])
                print(k,'perm',max(r['perm_max'] for r in p),
                      'pair',np.round([r['pair_norm'] for r in p],3))
            if component in AXES or k.startswith(('spread_','within_','between_','dual_','tied_','pooled_','signed_','unsigned_')):
                if support:
                    item['within_fraction'] = np.mean([r['within_fraction'] for r in p])
                    if 'regrouped' in p[0]:
                        item['regrouped'] = 100*np.mean([r['regrouped']['acc'] for r in p])
                item['off'] = 100*np.mean([r['without_spread']['acc'] for r in p])
                print(k,'perm',max(r['perm_max'] for r in p),
                      'equal pair',np.round([r['equal_pair'] for r in p],3))
            if k.startswith('shared_'):
                assert all(np.ptp(r['gamma'])==0 for r in p)
                print(k,'gamma',np.round([r['gamma'][0] for r in p],3),
                      'off',100*np.mean([r['without_gamma']['acc'] for r in p]),
                      'perm',max(r['perm_max'] for r in p),
                      'pair',np.round([r['pair_norm'] for r in p],2))
        summary.append(item)
        print(model,*np.round(list(item.values())[1:],3))
    if tag.startswith('joint'):
        for k in ('tied_set','pooled_set','spread_set','within_set','between_set'):
            print('dual vs',k,accuracy['dual_set']-accuracy[k])
    if support:
        for k in ('within_set','between_set'):
            print(k,'vs total',accuracy[k]-accuracy['spread_set'],'vs set',accuracy[k]-accuracy['set'])
    if contrast:
        for k in ('unsigned_set','dual_set','pooled_set','set','ordered'):
            print('signed vs',k,accuracy['signed_set']-accuracy[k])
    if diagonal:
        for k in ('xd_set','yd_set','diag_set','xyd_set'):
            print(k,'vs xy',accuracy[k]-accuracy['signed_set'])
    if coord:
        for k in ('localcoord','fullcoord','diagstart'):
            print(k,'vs set',accuracy[k]-accuracy['set'],'vs ordered',accuracy[k]-accuracy['ordered'])
    if heads:
        for k in ('set','freqhead','anglehead','localcoord','fullcoord'):
            print('phase vs',k,accuracy['phasehead']-accuracy[k])
    for k in (() if support or contrast or diagonal or coord or heads or paired else ('set','ordered')):
        if spread:
            print(k,'spread delta',accuracy['spread_'+k]-accuracy[k])
            continue
        for prefix in ('mag_','unit_',''):
            print(k,'vs',prefix+k,accuracy['shared_'+k]-accuracy[prefix+k])
    print('boundary',sum(r['epoch']==40 for r in rows),
          'peak',max(max(h[-1] for h in r['history']) for r in rows))
    save(tag+'_summary.json',summary)


if __name__=='__main__':
    report(sys.argv[1])
