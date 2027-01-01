"""Matched shuffled calibration, nested family counts, fixed held-out quartets."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .edge_decode_run import panel,check,geometry,features,predict,read,out,s

SIZES = (32,128,512)


def run(row,x):
    start = process_time()
    layers,_ = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    _,layout,_,mu = geometry(x)
    blocks = {}
    for i,batch in enumerate(np.split(x,len(x)//32)):
        v,_ = features(layers,p,batch)
        for k,a in v.items():
            if not i:
                blocks[k] = np.empty((len(x),2,a.shape[-1]))
            blocks[k][32*i:32*(i+1)] = a
    ids = np.arange(len(x))//4
    result = {}
    for k,v in blocks.items():
        result[k] = np.stack([predict(v,layout,mu,ids<n,ids>=max(SIZES)) for n in SIZES])
        assert np.isfinite(result[k]).all()
    result['cpu'] = process_time()-start
    return result


def main():
    doc = dict(sizes=SIZES)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for tag,seed in [('first',181091),('repeat',181101)]:
            train = panel(seed,max(SIZES),'mix',True)
            test = panel(seed+1,128,'mix',True)
            check(dict(train=train,test=test))
            x = np.concatenate([train[0],test[0]])
            rows = read('level_'+tag)['geo']
            jobs = [pool.submit(run,r,x) for r in rows]
            runs = [j.result() for j in jobs]
            doc[tag+'_target'] = geometry(test[0])[-1]
            for k in runs[0]:
                doc[tag+'_'+k] = np.stack([r[k] for r in runs])
    np.savez_compressed(out/'seam81_scale.npz',**doc)


if __name__=='__main__':
    main()
