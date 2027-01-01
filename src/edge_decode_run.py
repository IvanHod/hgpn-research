"""OPENBLAS_NUM_THREADS=1 python -m src.edge_decode_run first|repeat"""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .edge_decode import geometry,quantities,features,predict,s
from .level import panel,check
from .dual_run import read,out
from .run import save

MODES = ('clean','transfer','refit')
N = 512


def dataset(base):
    blocks = []
    for moved in (False,True):
        train,test = [panel(seed,N//4,'mix',moved) for seed in (base,base+1)]
        check(dict(train=train,test=test))
        blocks.extend([train[0],test[0]])
    x = np.concatenate(blocks)
    _,layout,_,mu = geometry(x)
    np.testing.assert_array_equal(mu[:2*N],mu[2*N:])
    return x,layout,mu


def run(row,mode,data,penalty=.01):
    t = process_time()
    x,layout,mu = data
    layers,initial = s.setup(row['seed'],mode!='sum',False)
    p = initial if mode=='init' else list(map(np.asarray,row['weights']))
    blocks,d = {},[]
    for i,a in enumerate(np.split(x,len(x)//32)):
        values,sigma = features(layers,p,a)
        d.append(sigma)
        for k,v in values.items():
            if i==0:
                blocks[k] = np.empty((len(x),*v.shape[1:]))
            blocks[k][32*i:32*(i+1)] = v
    d = np.concatenate(d)
    result = dict(singular=np.array([d.min(),(d[...,0]/d[...,-1]).max()]))
    idx = np.arange(len(x))//N
    for k,v in blocks.items():
        result[k] = np.stack([predict(v,layout,mu,idx==a,idx==b,penalty)
                              for a,b in [(0,1),(0,3),(2,3)]])
    result['cpu'] = process_time()-t
    return result


def main(name):
    base = dict(first=181011,repeat=181051)[name]
    data = dataset(base)
    z = read('level_'+name)
    raw = dict(target=data[2][N:2*N],layout=data[1][N:2*N])
    doc = dict(base=base,seeds=[r['seed'] for r in z['geo']],modes=MODES,
               targets=['first','second','join','slope'])
    with ProcessPoolExecutor(max_workers=3) as pool:
        for mode in ('init','geo','sum'):
            jobs = [pool.submit(run,r,mode,data) for r in z['sum' if mode=='sum' else 'geo']]
            runs = [job.result() for job in jobs]
            rec = doc[mode] = {}
            for k in runs[0]:
                v = np.stack([r[k] for r in runs])
                assert np.isfinite(v).all()
                if k in ('cpu','singular'):
                    rec[k] = v.tolist()
                    continue
                raw[mode+'_'+k] = v
                err = quantities(v)-quantities(raw['target'])
                rec[k] = np.sqrt(np.mean(err**2,axis=(2,3))).tolist()
                if mode=='geo':
                    print(k,np.sqrt(np.mean(err**2,axis=(0,2,3))).round(3).tolist(),flush=True)
    np.savez_compressed(out/f'edge_{name}.npz',**raw)
    save('edge_'+name+'.json',doc)


if __name__=='__main__':
    main(sys.argv[1])
