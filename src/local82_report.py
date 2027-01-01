"""Aggregate squared errors within a seed, keep the split and seed spread."""
import sys
import numpy as np
from .local82_probe import out,read,save


def summarize(stages):
    doc = dict(seam_targets=['first','second','join','slope'],curve_targets=[
        'position','slope','curvature','width','right_margin'],rows={})
    for stage in stages:
        name = 'local82_'+stage
        train = read(name)['rows']
        probe = read(name+'_probe')['rows']
        values = dict(np.load(out/(name+'.npz')))
        for w in sorted({r['width'] for r in train}):
            ids = [i for i,r in enumerate(train) if r['width']==w]
            rows = [train[i] for i in ids]
            checks = [probe[i] for i in ids]
            assert all((a['width'],a['seed'])==(b['width'],b['seed']) for a,b in zip(rows,checks))
            label = rows[0]['kind']+'_'+str(w)
            r = doc['rows'][label] = dict(params=rows[0]['params'],mac=rows[0]['mac'],
                train_s=sum(a['train_cpu_s'] for a in rows),probe_s=sum(a['cpu'] for a in checks),
                blank_confidence=np.mean([max(a['blank_prob']) for a in rows]),
                flip=np.mean([a['flip'] for a in rows]),min_rank=min(a['min_rank'] for a in checks),
                effective_rank=np.mean([a['effective_rank'] for a in checks]),
                max_p99_cond=max(a['condition'][1] for a in checks),
                noise={k:np.mean([a['background'][k]['relative_noise'] for a in checks])
                       for k in checks[0]['background']})
            for group in ('test','shift'):
                r[group] = {k:np.mean([a[group][k] for a in rows]) for k in ('acc','ce','macro','us')}
                r[group]['sd'] = np.std([a[group]['acc'] for a in rows])
                r[group]['cm'] = np.sum([a[group]['cm'] for a in rows],0).tolist()
            for k,errors in values.items():
                mse = (errors[ids]**2).mean(2)
                r[k] = dict(rmse=np.sqrt(mse.mean(0)).tolist(),sd=np.sqrt(mse).std(0).tolist(),
                            splits=np.sqrt(mse.reshape(2,3,*mse.shape[1:]).mean(1)).tolist())
            print(label,np.round([r['test'][k] for k in ('acc','sd','ce','us')]+
                  [r['shift']['acc'],r['flip'],r['effective_rank'],r['max_p99_cond'],r['blank_confidence']],3))
            for k in ['random','raw','physical','fields','span','ridge']:
                print(k,np.round([v[3] for v in r['seam_'+k]['rmse']]+r['curve_'+k]['rmse'][0],3))
    save('local82_summary.json',doc)


if __name__=='__main__':
    summarize(sys.argv[1:])
