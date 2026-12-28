"""OPENBLAS_NUM_THREADS=1 python -m src.augment augment [or augment_check]"""
import sys
import numpy as np
from .quarter import KINDS, trained, compare, save, sample, render, inside, audit, check

CASES = {'augment':(64000,(11,22,33)), 'augment_check':(65000,(44,55,66))}


class RandomTurns:
    def __init__(self,seed):
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(4,int)

    def __call__(self,x):
        codes = self.rng.integers(4,size=len(x))
        self.counts += np.bincount(codes,minlength=4)
        out = np.empty_like(x)
        for k in range(4):
            mask = codes==k
            out[mask] = np.rot90(x[mask],-k,axes=(1,2))
        return out


def report(rows,n):
    for k in KINDS:
        for aug in (False,True):
            g = [r for r in rows if r['kind']==k and r['augmented']==aug]
            h = np.array([r['history'] for r in g])
            p = [r['pooled'] for r in g]
            print(k,aug,h[:,[0,79],2].mean(0).round(3),round(h[:,:,4].max(),2),
                  np.mean([r['train_cpu_s'] for r in g]).round(3),
                  (100*np.mean([[r['flip'],*r['by_class']] for r in p],0)).round(2))
            for group in (g,p):
                a = 100*np.array([[r['full']['acc'],np.mean([r[d]['acc'] for d in
                                 ('left','right','up','down')])] for r in group])
                cm = np.sum([r['full']['cm'] for r in group],0)
                print(a.mean(0).round(3),a.std(0,ddof=1).round(2),
                      np.mean([[r['ce'],r['us']] for r in group],0).round(4),
                      cm.sum(1)-cm.diagonal(),cm[1,0])
            print('wide', (100*np.mean([r['wide'] for r in p],0)[:,0]/n).round(2),
                  round(100*np.mean([r['wide_pool'][0] for r in p])/n,2))


def main(tag):
    base,seeds = CASES[tag]
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    raw = sample(300,base+4)
    wide = raw[raw[:,0]==1]
    wide[:,7] = 1.
    wide[:,1] = np.deg2rad(12)
    wide[:,2:4] = [-.75/7,0]
    wide = wide[[inside(r) for r in wide]]
    panel = render(wide,14)
    check(wide,panel)
    def diagnose(fn):
        return audit(fn,images,safe,panel)
    rows = []
    for seed in seeds:
        for k in KINDS:
            for aug in (False,True):
                rotation_seed = base+100+seed
                transform = RandomTurns(rotation_seed) if aug else None
                r = trained(k,seed,ds,images,safe,diagnose,transform)
                r['pooled'] = r.pop('geometry')
                assert r['pooled']['turns'][0]==r['full']
                if aug:
                    assert transform.counts.sum()==64000
                    r.update(rotation_seed=rotation_seed,counts=transform.counts.tolist())
                rows.append(dict(r,augmented=aug))
    print(tag,safe.sum(),len(wide))
    report(rows,len(wide))
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),wide_seed=base+4,
                          wide_n=len(wide),runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
