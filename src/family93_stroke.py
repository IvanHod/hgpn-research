"""Within-line matched translations. Matching never uses model outputs."""
import sys
import numpy as np
from .family93 import STUDY
from .family91 import evaluate, DIMS
from .shift85 import raster, sample

SEEDS = (193111,193151)
DIST = np.arange(1,21)/40


def rms(x):
    return np.sqrt(np.mean(x*x,axis=-1))


def make(seed,n=400):
    rows = sample(n,seed)
    rows = rows[rows[:,0]==0]
    theta = rows[:,1]
    t = np.column_stack([np.cos(theta),np.sin(theta)])
    normal = np.column_stack([-t[:,1],t[:,0]])
    x,ok = raster(rows,(0,0))
    along,cross,matched,length,errors = [],[],[],[],[]
    visible = ok.copy()
    for sign in (1,-1):
        a,va = raster(rows,.5*sign*t)
        b,vb = map(np.stack,zip(*(raster(rows,d*sign*normal) for d in DIST)))
        visible &= va & vb[-1]
        mismatch = abs(rms(b-x)-rms(a-x))
        j = np.where(vb,mismatch,np.inf).argmin(0)
        ix = j,np.arange(n)
        visible &= vb[ix]
        along.append(a)
        cross.append(b[-1])
        matched.append(b[ix])
        length.append(DIST[j])
        errors.append(mismatch[ix])
    views = np.stack([x,*along,*cross,*matched])
    return dict(rows=rows,x=views,rms=rms(views-x),length=np.stack(length),
                visible=visible,valid=visible&(np.max(errors,0)<=.01),
                diagonal=np.abs(np.cos(2*theta))<=np.sqrt(.5))


def diagnose(row,x):
    layer,_,z,q,_ = evaluate(row,x)
    h = layer.fields(q)[0]
    phase = np.abs(np.angle(np.exp(1j*(q[...,1]-q[0,...,1]))))
    return dict(pred=z.argmax(-1),phase=phase.mean(-1),
                field=rms(h-h[0]).mean(-1),margin=z[...,0]-z[...,1:].max(-1))


def describe(d,obs,keep):
    if not keep.any():
        return None
    def avg(x):
        return x[1:,keep].reshape(3,2,-1).mean((1,2)).tolist()
    loss = obs['pred']!=0
    return dict(n=int(keep.sum()),distance=d['length'][:,keep].mean(),rms=avg(d['rms']),
                error=avg(loss),phase=avg(obs['phase']),field=avg(obs['field']),
                margin=avg(obs['margin']),initial=obs['margin'][0,keep].mean(),
                predictions=[np.bincount(p.ravel(),minlength=4).tolist()
                             for p in obs['pred'][1:,keep].reshape(3,2,-1)])


def run(i):
    d = make(SEEDS[i])
    out = []
    raw = dict(d)
    for aug in (0,1):
        rows = STUDY.read(f'runs_{i}_{aug}.json')
        for seed in range(STUDY.starts[i],STUDY.starts[i]+3):
            for w in (2,4):
                models = {r['mode']:diagnose(r,d['x']) for r in rows if r['seed']==seed and r['w']==w}
                shared = np.logical_and.reduce([models[k]['pred'][0]==0 for k in ('ring','gabor')])
                for name in DIMS:
                    obs = models[name]
                    key = f'{name}{w}_{aug}_{seed}'
                    raw.update({key+'_'+k:v for k,v in obs.items()})
                    ok = obs['pred'][0]==0
                    masks = dict(visible=ok&d['visible'],own=ok&d['valid'],
                                 shared=shared&d['valid'],diagonal=shared&d['valid']&d['diagonal'],
                                 axial=shared&d['valid']&~d['diagonal'])
                    group = {k:describe(d,obs,m) for k,m in masks.items()
                             if k in ('visible','own') or name in ('ring','gabor')}
                    out.append(dict(key=key,groups=group))
    np.savez_compressed(STUDY.root/f'stroke_{i}.npz',**raw)
    STUDY.write(f'stroke_{i}.json',out)
    print(i,d['visible'].sum(),d['valid'].sum())
    for k in ('ring','gabor'):
        group = [r['groups']['shared'] for r in out if r['key'].startswith(k+'4_0_')]
        print(k,[r['n'] for r in group],*(np.mean([r[m] for r in group],0) for m in ('rms','error','phase')))


if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        run(i)
