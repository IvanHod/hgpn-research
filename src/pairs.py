"""OPENBLAS_NUM_THREADS=1 python -m src.pairs pairs [or pairs_check]"""
import sys
import json
import numpy as np
from .quarter import (KINDS, trained, compare, save, sample, render, inside,
                      orbit, raster, timing, metrics)
from .run import out

CASES = {'pairs':(66000,(11,22,33)), 'pairs_check':(67000,(44,55,66))}
MODES = {'one':(0,), 'adjacent':(0,1), 'opposite':(0,2), 'four':(0,1,2,3)}


def ce(z,y):
    return (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()


def rotated_scores(z,indices):
    return sum(np.roll(z,-i,axis=0) for i in indices)/len(indices)


def predict(fn,x,indices):
    z = fn(x)
    if len(indices)==1:
        return z
    for i in indices[1:]:
        z = z+fn(raster(x,i))
    return z/len(indices)


def audit(fn,val,images,safe,panel):
    vx,vy = val
    v = orbit(fn,vx)
    x,y = images['base']
    z = orbit(fn,x)
    w = orbit(fn,panel)
    shifts = {k:orbit(fn,a[safe]) for k,(a,_) in images.items() if k!='base'}
    modes = {}
    for key,idx in MODES.items():
        scores = rotated_scores(z,idx)
        pred = scores.argmax(2)
        np.testing.assert_allclose(predict(fn,x,idx),scores[0],atol=1e-10,rtol=0)
        flip = (pred!=pred[0]).any(0)
        wp = rotated_scores(w,idx).argmax(2)
        row = dict(validation=ce(rotated_scores(v,idx)[0],vy),
                   full=metrics(y,pred[0]),ce=ce(scores[0],y),
                   flip=flip.mean(),by_class=[flip[y==i].mean() for i in range(4)],
                   wide=[np.bincount(p,minlength=4).tolist() for p in wp],
                   us=timing(lambda a: predict(fn,a,idx),x))
        for d,u in shifts.items():
            row[d] = metrics(y[safe],rotated_scores(u,idx)[0].argmax(1))
        modes[key] = row
    assert modes['four']['flip']==0
    return modes


def select(rows):
    return {k:min(('adjacent','opposite'),key=lambda m:np.mean([
            r['modes'][m]['validation'] for r in rows if r['kind']==k])) for k in KINDS}


def report(rows,n):
    for k in KINDS:
        g = [r for r in rows if r['kind']==k]
        h = np.array([r['history'] for r in g])
        print(k,h[:,[0,79],2].mean(0).round(3),round(h[:,:,4].max(),2),
              round(np.mean([r['train_cpu_s'] for r in g]),3))
        for m in MODES:
            group = [r['modes'][m] for r in g]
            a = 100*np.array([[r['full']['acc'],np.mean([r[d]['acc'] for d in
                             ('left','right','up','down')])] for r in group])
            cm = np.sum([r['full']['cm'] for r in group],0)
            print(m,a.mean(0).round(3),a.std(0,ddof=1).round(2),
                  np.mean([[r['validation'],r['ce'],r['us'],100*r['flip']] for r in group],0).round(4),
                  cm.sum(1)-cm.diagonal(),round(100*np.mean([np.array(r['wide'])[:,0] for r in group])/n,2))


def main(tag):
    base,seeds = CASES[tag]
    frozen = None if tag=='pairs' else json.loads((out/'pairs.json').read_text())['selected']
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    raw = sample(300,base+4)
    wide = raw[raw[:,0]==1]
    wide[:,7] = 1.
    wide[:,1] = np.deg2rad(12)
    wide[:,2:4] = [-.75/7,0]
    wide = wide[[inside(r) for r in wide]]
    panel = render(wide,14)
    def diagnose(fn):
        return audit(fn,ds['val'],images,safe,panel)
    rows = [trained(k,s,ds,images,safe,diagnose) for k in KINDS for s in seeds]
    for r in rows:
        r['modes'] = r.pop('geometry')
        one = r['modes']['one']
        for key in ('full','left','right','up','down'):
            assert one[key]==r[key]
        np.testing.assert_allclose(one['validation'],r['history'][r['epoch']-1][2])
    selected = frozen or select(rows)
    print(tag,safe.sum(),len(wide),selected)
    report(rows,len(wide))
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),wide_seed=base+4,
                          wide_n=len(wide),selected=selected,runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
