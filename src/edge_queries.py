"""Probe fixed G restrictions at the actual quadrant, with one decoder per position."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .edge_probe import training,fields,seam,BORDER,INDEX,s
from .transfer_run import model,seeds,panels
from .run import out
import json
from .transfer_report import stats


def queries(layers,p,x):
    b = fields(layers,p,x)[1].reshape(-1,4,49,8)
    g = s.restrict(layers[1].fields(p[2])[0])
    g = g/np.sqrt(s.EPS+(g*g).sum(-2,keepdims=True))
    pg = s.project(b,g)[0]
    yield 'scores', (g*pg).sum(-2)
    yield 'traces', pg[:,:,BORDER,:].reshape(len(x),4,-1)
    yield 'traces8', pg[:,:,BORDER,:8].reshape(len(x),4,-1)


def fit(layers,p,x):
    y = x[:,:,BORDER]
    weights = {}
    for k,f in queries(layers,p,x):
        z = (f-f.mean(0)).transpose(1,0,2)
        gram = z.swapaxes(1,2)@z
        lam = .01*np.trace(gram,axis1=1,axis2=2)/gram.shape[-1]
        w = np.linalg.solve(gram+lam[:,None,None]*np.eye(gram.shape[-1]),
                            z.swapaxes(1,2)@(y-y.mean(0)).transpose(1,0,2))
        bias = y.mean(0)-np.einsum('hf,hfk->hk',f.mean(0),w)
        weights[k] = w,bias
    return weights


def predict(weights,k,f):
    w,bias = weights[k]
    return np.einsum('bhf,hfk->bhk',f,w)+bias


def run(source,seed,train,examples):
    l,p = model(source,seed)
    t = process_time()
    weights = fit(l,p,train)
    rows = []
    for panel,label,name,x in examples:
        scores = {}
        for k,f in queries(l,p,x):
            y = predict(weights,k,f)
            gap = np.stack([seam(y[:,:,INDEX],h) for h in range(4)],1)
            scores[k] = dict(mse=np.square(x[:,:,BORDER]-y).mean(),
                             outcomes=np.where(abs(gap)<=1e-12,0,np.sign(gap)).astype(int).tolist())
        rows.append(dict(panel=panel,label=label,name=name,scores=scores))
    return dict(seed=seed,cpu=process_time()-t,rows=rows)


def main():
    examples = [(i,*a) for i in [165001,165002,165003,165004] for a in panels(i,128)]
    train = training()
    result = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ['init','AC','AD']:
            jobs = [pool.submit(run,source,seed,train,examples) for seed in seeds]
            runs = [j.result() for j in jobs]
            summary = {}
            for a in (165001,165003):
                for label in [0,2]:
                    for name in ['matched','equal','natural']:
                        key = f'{a}_{label}_{name}'
                        group = [[r['scores'] for run in runs for r in run['rows']
                                  if (r['panel'],r['label'],r['name'])==(i,label,name)]
                                 for i in (a,a+1)]
                        summary[key] = {k:stats(.5+.5*np.array([[v[k]['outcomes'] for v in g]
                                        for g in group])) for k in group[0][0]}
                        print(source,key,*[round(100*v['mean'],2) for v in summary[key].values()])
            result[source] = dict(runs=runs,summary=summary)
    (out/'edge_queries.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
