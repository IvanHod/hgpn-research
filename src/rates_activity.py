"""OPENBLAS_NUM_THREADS=1 python -m src.rates_activity"""
import numpy as np
from .rates import pair, compare, save, RATES


def main():
    splits = [51001,51002,51003]
    ds,images,safe = compare.dataset(splits)
    rows = [r for seed in range(101,125) for r in pair('mlp2',seed,ds,images,safe)]
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a['active'][0]==b['active'][0] and a['seed']==b['seed']
    masks = []
    for lr in RATES:
        g = [r for r in rows if r['lr']==lr]
        path = np.array([r['active'] for r in g])
        dead = np.array([r['active'][r['epoch']] for r in g])==0
        masks.append(dead.any(1))
        acc = np.array([r['full']['acc'] for r in g])
        print(lr,'inactive counts 0/1/2',np.bincount(dead.sum(1),minlength=3),
              'any inactive epochs 0/1/5/80',(path[:,[0,1,5,80]]==0).any(2).sum(0),
              'accuracy',acc.mean(),acc.std(ddof=1),'selected',sum(r['selected'] for r in g))
    print('both healthy, low only inactive, high only inactive, both inactive',
          np.bincount(2*masks[0]+masks[1],minlength=4))
    save('rates_activity.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),runs=rows))


if __name__=='__main__':
    main()
