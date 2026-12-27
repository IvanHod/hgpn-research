"""OPENBLAS_NUM_THREADS=1 python -m src.prototype_unit"""
from time import process_time
import numpy as np
from .prototypes import CASES, affine, means, compare, prototype, save


def unit(x):
    a = x.reshape(len(x),-1)
    return (a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)).reshape(x.shape)


def normalized(data):
    return {k:(unit(x),y) for k,(x,y) in data.items()}


if __name__=='__main__':
    for tag,(base,_) in CASES.items():
        splits = [base+i for i in (1,2,3)]
        ds,images,safe = compare.dataset(splits)
        row = prototype(normalized(ds),normalized(images),safe)
        x,y = ds['train']
        t = process_time()
        for _ in range(30):
            fn = affine(means(unit(x),y))
        row['inclusive_train_s'] = (process_time()-t)/30
        batch = images['base'][0][:100]
        t = process_time()
        for _ in range(30):
            fn(unit(batch))
        row['inclusive_us'] = (process_time()-t)*1e6/3000
        print(row['inclusive_train_s'],row['inclusive_us'])
        print(tag,row['full']['acc'],row['base']['acc'],
              np.mean([row[k]['acc'] for k in ('up','down','left','right')]),
              row['full']['cm'],row['max_error'],row['train_cpu_s'],row['us'])
        save(tag+'_unit.json',dict(splits=splits,safe=int(safe.sum()),run=row))
