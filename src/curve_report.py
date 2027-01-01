"""Paired effects on fixed test panels and relative Frobenius errors."""
import sys
import numpy as np
from .step_run import GROUPS,out
from .brightness_report import correct,bootstrap,save


def report(name):
    z = dict(np.load(out/f'curve_{name}.npz'))
    doc = {k:z[k].tolist() for k in ('base','seeds','cpu')}
    doc['max_condition'] = (z['sigma'][...,0]/z['sigma'][...,-1]).max()
    for group in GROUPS:
        def get(key):
            return z[group+'_'+key]
        stats = bootstrap(dict(y=get('y'),delta=get('delta')),group)
        r = doc[group] = {}
        r['radius_hit'] = [float(correct(np.sign(a[0].mean())*a[1:]).mean()) for a in get('delta')[[0,4]]]
        for mode in 'MR':
            e = get(mode+'_sse')
            rel = np.sqrt(e[:,:,1:]/e[:,:,:1])
            r[mode+'_errors'] = rel.tolist()
            print(group,mode,rel.mean(0).round(3).tolist())
        changes = {}
        for k in ('pixel','linear','second','full','proj','normal','G'):
            a,b = [correct(get(m+'_'+k)) for m in 'MR']
            changes[k] = b-a
            row = r[k] = dict(M=stats(a),R=stats(b),change=stats(b-a),
                              lost=stats(a*(1-b)),gained=stats((1-a)*b))
            if name=='repeat' and group=='ordinary':
                for source in GROUPS[:2]:
                    t = correct(get('R_'+k+'_'+source))
                    row[source] = stats(t)
                    row[source+'_gap'] = stats(t-b)
            print(k,*[round(100*row[m]['mean'],2) for m in ('M','R','change','lost','gained')])
        for k in ('linear','second','proj'):
            v = r['full_minus_'+k] = stats(changes['full']-changes[k])
            print(k,np.round(np.array([v['mean'],*v['ci']])*100,2))
    save(f'curve_{name}.json',doc)


if __name__=='__main__':
    report(sys.argv[1])
