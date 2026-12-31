"""OPENBLAS_NUM_THREADS=1 python -m src.trace_blank"""
import json
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .trace_match import prepare,traces,bank,s,assignment,neighbors,EDGES
from .transfer_run import model,seeds,panels
from .run import out


def gap(a,b):
    return assignment((-np.square(a-b).sum((2,3,4))).reshape(-1,2,2))


def compare(op,blank,g,h):
    norm = np.sqrt(np.square(g).sum((1,2))+s.EPS)[:,None,None,None,:]
    a,b,_ = traces(op,g,h)
    u,v,_ = traces(np.broadcast_to(blank,op.shape),g,h)
    data = {}
    for tag,left,right in [('raw',a,b),('delta',a-u,b-v)]:
        x,y = left/norm,right/norm
        data[tag+'_signed'] = gap(x,y)
        data[tag+'_abs'] = gap(abs(x),abs(y))
        # Norm across templates per spatial coordinate, preserving both edges.
        x,y = [np.linalg.norm(t,axis=-1,keepdims=True) for t in (x,y)]
        data[tag+'_norm'] = gap(x,y)
        data[tag+'_reverse'] = gap(x,y[:,:,:,::-1])
        data[tag+'_flat'] = gap(x.mean(3,keepdims=True),y.mean(3,keepdims=True))
    return data


def measure(l,p,x):
    b = bank(l,p,x)
    op = s.project(b,np.eye(49))[0]
    blank = s.project(bank(l,p,np.zeros_like(x[:1])),np.eye(49))[0]
    result = []
    for h in range(4):
        a,c = neighbors(x[:,:,EDGES],h)
        d = dict(supported=((a.sum((1,2))>0)&(c.sum((1,2))>0)).reshape(-1,2).all(1))
        for stage,(_,g) in zip(('before','after'),prepare(l,p,b,h)):
            for k,v in compare(op,blank,g,h).items():
                d[stage+'_'+k] = v
        np.testing.assert_allclose(d['before_raw_signed'],d['before_delta_signed'],atol=1e-12)
        result.append(d)
    data = {}
    for k in result[0]:
        a = np.stack([d[k] for d in result],1).astype(float)
        data[k] = np.where(abs(a)<=1e-12,0,np.sign(a)).astype(int).tolist()
    return data


def run(source,seed,examples):
    l,p = model(source,seed)
    records = []
    for panel,label,name,x in examples:
        t = process_time()
        data = measure(l,p,x)
        records.append(dict(panel=panel,label=label,name=name,cpu=process_time()-t,data=data))
    return dict(seed=seed,records=records)


if __name__=='__main__':
    examples = [(i,*a) for i in (166003,166004) for a in panels(i,128)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ('init','AC','AD'):
            jobs = [pool.submit(run,source,seed,examples) for seed in seeds]
            rows = [j.result() for j in jobs]
            (out/f'blank66_{source}.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
            print(source,sum(a['cpu'] for r in rows for a in r['records']),flush=True)
