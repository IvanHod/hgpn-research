"""OPENBLAS_NUM_THREADS=1 python -m src.quarter quarter [or quarter_check]"""
import sys
from time import process_time
import numpy as np
from .geometry import KINDS, trained, compare, save, inside, sample, render
from .run import metrics

CASES = {'quarter':(62000,(11,22,33)), 'quarter_check':(63000,(44,55,66))}


def turn(rows,k):
    r = rows.copy()
    r[:,1] += k*np.pi/2
    for _ in range(k%4):
        r[:,2:4] = np.column_stack((-r[:,3],r[:,2]))
    return r


def raster(x,k):
    return np.rot90(x,-k,axes=(1,2)).copy()


def check(rows,x):
    error = max(np.max(abs(render(turn(rows,k),14)-raster(x,k))) for k in range(4))
    assert error < 1e-10, error
    return float(error)


def orbit(fn,x):
    return np.stack([fn(raster(x,k)) for k in range(4)])


def timing(fn,x):
    t = process_time()
    for _ in range(30):
        fn(x[:100])
    return (process_time()-t)*1e6/3000


def audit(fn,images,safe,panel):
    x,y = images['base']
    z = orbit(fn,x)
    pred = z.argmax(2)
    flip = (pred!=pred[0]).any(0)
    avg = z.mean(0)
    for k in range(1,4):
        np.testing.assert_allclose(np.roll(z,k,axis=0).mean(0),avg,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(np.roll(z,k,axis=0).mean(0).argmax(1),avg.argmax(1))
    def pooled(v):
        return orbit(fn,v).mean(0)
    wide = orbit(fn,panel).argmax(2)
    result = dict(full=metrics(y,avg.argmax(1)),turns=[metrics(y,p) for p in pred],
                  ce=(np.logaddexp.reduce(avg,axis=1)-avg[np.arange(len(y)),y]).mean(),
                  flip=flip.mean(),by_class=[flip[y==c].mean() for c in range(4)],
                  corrected=int(((pred[0]!=y)&(avg.argmax(1)==y)).sum()),
                  lost=int(((pred[0]==y)&(avg.argmax(1)!=y)).sum()),
                  wide=[np.bincount(p,minlength=4).tolist() for p in wide],
                  wide_pool=np.bincount(pooled(panel).argmax(1),minlength=4).tolist(),
                  us=timing(pooled,x))
    for key,(v,t) in images.items():
        result[key] = metrics(t[safe],pooled(v).argmax(1)[safe])
    return result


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
    err = max(check(sample(200,splits[2]),images['base'][0]),check(wide,panel))
    def diagnose(fn):
        return audit(fn,images,safe,panel)
    rows = [trained(k,s,ds,images,safe,diagnose) for k in KINDS for s in seeds]
    for r in rows:
        r['pooled'] = r.pop('geometry')
        assert r['pooled']['turns'][0]==r['full']
    print(tag,safe.sum(),len(wide),err)
    for k in KINDS:
        g = [r for r in rows if r['kind']==k]
        h = np.array([r['history'] for r in g])
        p = [r['pooled'] for r in g]
        print(k,h[:,[0,79],2].mean(0).round(3),round(h[:,:,4].max(),2),
              np.mean([r['train_cpu_s'] for r in g]).round(3),
              (100*np.mean([[r['flip'],*r['by_class']] for r in p],0)).round(2),
              np.sum([[r['corrected'],r['lost']] for r in p],0))
        for group in (g,p):
            a = 100*np.array([[r['full']['acc'],np.mean([r[d]['acc'] for d in
                             ('left','right','up','down')])] for r in group])
            cm = np.sum([r['full']['cm'] for r in group],0)
            print(a.mean(0).round(3),a.std(0,ddof=1).round(2),
                  np.mean([[r['ce'],r['us']] for r in group],0).round(4),
                  cm.sum(1)-cm.diagonal(),cm[1,0])
        print('wide line', (100*np.mean([r['wide'] for r in p],0)[:,0]/len(wide)).round(2),
              100*np.mean([r['wide_pool'][0] for r in p])/len(wide))
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),wide_seed=base+4,
                          wide_n=len(wide),max_error=err,runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
