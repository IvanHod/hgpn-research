"""Paired test-set contrasts. Retain all versions of each original pair together."""
import sys
import numpy as np
from .step_run import GROUPS, out
from .step_cross import effects
from .brightness_report import bootstrap, correct
from .run import save


def main(stage):
    doc = dict(np.load(out/f'step_{stage}.npz'))
    report = dict(cpu=doc['cpu'].tolist(),seeds=doc['seeds'].tolist())
    for group in GROUPS:
        cov = {k:doc[group+'_'+k] for k in ('y','delta')}
        stats = bootstrap(cov,group)
        info = dict(ids=doc[group+'_ids'].tolist())
        for i,k in [(0,'raw'),(4,'rank')]:
            delta = cov['delta'][i]
            info['radius_'+k] = dict(gap=abs(delta[1:]).mean(),
                                     acc=correct(np.sign(delta[0].mean())*delta[1:]).mean())
        for metric in ['euclid','field'][:1+(stage=='repeat')]:
            prefix = group+'_'+metric+'_'
            v = {k[len(prefix):]:correct(a) for k,a in doc.items()
                 if k.startswith(prefix) and a.ndim==3}
            for key in ['pixel','response','corr','delta','norm','unit','H','G']:
                v[key+'_change'] = v[key+'R']-v[key+'M']
                v[key+'_refit_gain'] = v[key+'R']-v['fixed_'+key+'R']
            for key in ['H','G']:
                for k,a in effects(*(v[key+t] for t in 'MLDR')).items():
                    v[key+'_'+k] = a
                v[key+'_direction_minus_length'] = v[key+'_direction']-v[key+'_length']
                v[key+'_lost'] = v[key+'M']*(1-v[key+'R'])
                v[key+'_rescued'] = (1-v[key+'M'])*v[key+'R']
                if group=='ordinary':
                    for source in GROUPS[:2]:
                        u = source+'_'+key
                        v[u+'_change'] = v[u+'R']-v[u+'M']
                        v[u+'_transfer'] = v[u+'R']-v[key+'R']
            v['field_minus_step'] = v['H_change']-v['delta_change']
            v['step_minus_corr'] = v['delta_change']-v['corr_change']
            v['G_minus_H'] = v['G_change']-v['H_change']
            if metric=='euclid':
                baseline = v
            else:
                for key in ['HM','HR','GM','GR']:
                    np.testing.assert_array_equal(v[key],baseline[key])
                for key in ['H_direction','G_direction']:
                    v[key+'_metric_shift'] = v[key]-baseline[key]
            info[metric] = {k:stats(a) for k,a in v.items()}
            info[metric]['skipped'] = doc[prefix+'skip'].tolist()
            for k in ['corr_change','delta_change','H_total','H_length','H_direction',
                      'G_total','G_length','G_direction']:
                r = info[metric][k]
                print(group,metric,k,np.round([r['mean'],*r['ci']],4))
        report[group] = info
    save('step_'+stage+'.json',report)


if __name__=='__main__':
    main(sys.argv[1])
