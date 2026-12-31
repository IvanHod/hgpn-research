"""OPENBLAS_NUM_THREADS=1 python -m src.residual_run"""
import json
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .span_residual import local,maps,norm2,relative,restrict,model,seeds,s
from .transfer import panels
from .trace_swap import swap
from .trace_mass import normalize
from .refit_report import out


def query(layers,p,b,h):
    v = np.delete(np.arange(4),h)
    field,j = layers[1].fields(p[2])
    dg = s.fit_score(b[:,v],s.restrict(field)[v],True)[1]
    grad = np.einsum('btpo,dtpo->bod',dg,s.restrict(j.swapaxes(0,1))[:,v])
    q = p[2]+4*s.sigmoid(p[3])*grad
    g,t = restrict(layers[1],q)
    winner = s.fit_score(b[:,v],g[:,v],True)[0].argmax(1)
    return g,t,winner


def pick(values,index):
    return np.take_along_axis(values,index[:,None],axis=-1)[:,0]


def compare(b,e,m,g,t,h,winner):
    n = len(g)
    # Shape N x 2 x pixels x templates. Correct target first, paired rival second.
    ids = np.stack([np.arange(n),np.arange(n)^1],1)
    coeff = m[ids,h]@g[:,None,h]
    pred = b[ids,h]@coeff
    trace = e[ids,h]@coeff
    grid = relative(pred,g[:,None,h])
    cut = relative(trace,t[:,None,h])
    a,c = h^1,h^2
    left = np.concatenate([e[:,a,:7]@(m[:,a]@g[:,a]),
                           e[:,c,7:]@(m[:,c]@g[:,c])],1)
    seam = norm2(left[:,None]-trace)/(norm2(g.reshape(n,196,32))[:,None]+s.EPS)
    result = {}
    for key,err in [('grid',grid),('cut',cut)]:
        result[key] = pick(err[:,0],winner)
        result[key+'_best'] = err[:,0].min(1)  # descriptive lower bound only
        result[key+'_mean'] = err[:,0].mean(1)
    result['coeff'] = np.sqrt(pick(norm2(coeff[:,0]),winner))
    for key,err in [('grid',grid**2),('cut',cut**2),('seam',seam)]:
        for rule,values in [('one',pick(err[:,0],winner)-pick(err[:,1],winner)),
                            ('all',(err[:,0]-err[:,1]).mean(1))]:
            gap = -values.reshape(-1,2).mean(1)
            result[key+'_'+rule] = (gap>1e-12)+.5*(np.abs(gap)<=1e-12)
    return result


def measure(layers,p,x,exchange=False):
    b,e = local(layers,p,x)
    ops,rank,cond,d = maps(b)
    rows = []
    for h in range(4):
        g,t,win = query(layers,p,b,h)
        if exchange:
            b0,e0 = local(layers,p,swap(x,h))
            operators = maps(b0)[0]
        else:
            b0,e0,operators = b,e,ops
        r = dict(energy=pick(norm2(g[:,h]),win))
        for key,m in zip(('svd','ridge'),operators):
            vals = compare(b0,e0,m,g,t,h,win)
            r.update({key+'_'+k:v for k,v in vals.items()})
        rows.append(r)
    data = {k:np.stack([a[k] for a in rows],1) for k in rows[0]}
    return dict(rank_min=int(rank.min()),cond_max=cond.max(),min_sigma=d.min(),
                data={k:v.round(8).tolist() for k,v in data.items()})


def run(source,seed,examples):
    layers,p = model(source,seed)
    rows = []
    for panel,label,name,x in examples:
        start = process_time()
        result = measure(layers,p,x,name=="swap")
        rows.append(dict(panel=panel,label=label,name=name,cpu=process_time()-start,**result))
    return dict(seed=seed,rows=rows)


def batches():
    for panel in (168001,168002,168003,168004):
        for label,name,x in panels(panel,64):
            if name=='equal':
                continue
            yield panel,label,name,x
            if name=='matched':
                yield panel,label,'fixed',normalize(x,False)
                yield panel,label,'swap',x


if __name__=='__main__':
    examples = list(batches())
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ('init','AC','AD'):
            jobs = [pool.submit(run,source,seed,examples) for seed in seeds]
            rows = [job.result() for job in jobs]
            (out/f'residual_{source}.json').write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n')
            print(source,sum(a['cpu'] for r in rows for a in r['rows']),flush=True)
