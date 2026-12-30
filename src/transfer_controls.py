"""Frozen classifiers on a common new balanced test panel."""
from time import process_time
import numpy as np
from .refit_report import read,case,controls,metrics,save
from . import interactions as m,subspace as s
from .hierarchy_run import data,keys,sample


def main():
    x,y = data(sample(200,164005))
    test = keys((x,y))
    rows = []
    for source,base,control,one in [('AC',102000,'span_base','refit_repeat'),
                                     ('AD',103000,'refit_base','refit_one')]:
        for i,n in enumerate([200,50,200],1):
            assert not test & keys(data(sample(n,base+i)))
        costs = read('refit_'+source+'_summary')['summary']
        for r in read(control)['runs']+read(one)['runs']:
            w,o,k = case(r)
            assert (w,o,k) in controls or k=='geo_unit'
            name = k if o else k+str(w)
            if k=='geo_unit':
                layers,_ = s.setup(r['seed'],True,False)
                fn = s.forward
            else:
                layers,_ = m.setup(r['seed'],w,o,k)
                fn = m.forward
            p = list(map(np.asarray,r['weights']))
            start = process_time()
            z = np.concatenate([fn(layers,p,a)[0] for a in np.split(x,8)])
            elapsed = process_time()-start
            ce = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
            rows.append(dict(source=source,model=name,seed=r['seed'],params=r['params'],
                             mac=costs[name]['mac'],ce=ce,us=elapsed*1e6/len(y),
                             **metrics(y,z.argmax(1))))
    assert len(rows)==36
    save('transfer_controls.json',rows)


if __name__=='__main__':
    main()
