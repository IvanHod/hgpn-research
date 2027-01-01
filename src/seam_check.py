"""Fresh transfer check using a blank reference, without quartet labels at inference."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .seam import panel,audit,split
from .seam_probe import extract,setup,CASES,read,save,probe,metrics


def halves(x):
    tiles = split(x)
    active = tiles.any(-1)
    assert np.all(active.sum(1)==2)
    a = tiles*(active.cumsum(1)==1)[...,None]
    a = a.reshape(-1,2,2,7,7).transpose(0,1,3,2,4).reshape(x.shape)
    return a,x-a


def features(m,layers,p,x):
    values = extract(layers,p,x)
    a,b = halves(x)
    def step(v):
        return np.concatenate([m.forward(layers,p,u)[1][1] for u in np.split(v,len(v)//20)])
    contrast = step(x)-step(a)-step(b)+m.forward(layers,p,x[:1]*0)[1][1]
    return dict(blank=contrast.reshape(len(x),-1),perm=values['res_step'],full=values['geo_step'])


def run(row,ds):
    t = process_time()
    m,layers,_,_ = setup(CASES[0],row['seed'])
    p = list(map(np.asarray,row['weights']))
    x = {k:features(m,layers,p,a) for k,(a,_) in ds.items()}
    result = dict(seed=row['seed'])
    for train in ('train','bend'):
        y = ds[train][1]
        for key,u in x[train].items():
            center = u.mean(0)
            for test in ('gap','near','tangent'):
                z = probe(u-center,2*y-1,x[test][key]-center)
                r = metrics(np.column_stack((-z,z))/2,ds[test][1])
                del r['margins']
                result[train+'_'+key+'_'+test] = r
    result['cpu'] = process_time()-t
    return result


if __name__=='__main__':
    doc = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,base in [('first',179091),('repeat',179101)]:
            z = read('seam_'+name)
            ds = {k:panel(base+i,100,k) for i,k in enumerate(('gap','near','tangent'))}
            ds['train'] = panel(z['base'],75)
            ds['bend'] = panel(base+3,75,'tangent')
            audit(ds)
            jobs = [pool.submit(run,r,ds) for r in z['geo']]
            doc[name] = [job.result() for job in jobs]
    save('seam_check.json',doc)
