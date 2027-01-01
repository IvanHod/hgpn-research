"""Matched parameter controls, conditional field associations and edge transfer."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from scipy.stats import rankdata
from .shift86 import panel, save
from .shift85 import MOVES, grid, setup, forward
from .shift85_heads import head
from .shift85_fields import match
from .edge_decode import decode
from .dual_run import pack


def association(layer,p,v,t,mask):
    # Residualize ranks within class and direction. Binary outcome is a class flip.
    rows = []
    x = v[0]
    z,(q,_,_) = forward(layer,p,x)
    h = layer.fields(q)[0]
    for i,(dx,dy) in enumerate(MOVES):
        if abs(dx)+abs(dy)!=.5:
            continue
        u = v[i]
        a,(b,_,_) = forward(grid(layer),p,u)
        raw = layer.fields(b)[0]
        aligned = grid(layer,dx,dy).fields(b)[0]
        xx,yy = np.meshgrid(np.arange(-2,3)+dx,np.arange(-2,3)+dy)
        keep = ((abs(xx)<=2)&(abs(yy)<=2)).ravel()
        ref = h[:,:,keep]
        errors = np.column_stack([match(ref,raw[:,:,keep]),match(ref,aligned[:,:,keep])])
        flip = z.argmax(1)!=a.argmax(1)
        for c in range(4):
            k = (t==c)&mask[i]
            delta = rankdata(np.linalg.norm(x[k]-u[k],axis=1))
            design = np.column_stack([np.ones(len(delta)),delta])
            y = np.column_stack([rankdata(errors[k],axis=0)/len(delta),flip[k]])
            rows.append(y-design@np.linalg.lstsq(design,y,rcond=None)[0])
    grid(layer)
    return np.corrcoef(np.vstack(rows).T)[:-1,-1].tolist()


def seam(seed,n,changed):
    rng = np.random.default_rng(seed)
    pos,slope,width,bend = rng.uniform([-.6,-.28,.42,-.22],[.6,.28,.68,.22],(n,4)).T
    u = np.arange(5)+.5
    y = pos[:,None]+slope[:,None]*u
    if changed:
        y += bend[:,None]*np.maximum(u-1.5,0)**2
    x = np.exp(-.5*((np.arange(-2,3)[:,None]-y[:,None,:])/width[:,None,None])**2)
    return x,np.column_stack([pos,slope])


def transfer(layer,p,seed,base):
    parts = [seam(base+j,192,flag) for flag in (False,True) for j in (0,1)]
    x,y = map(np.concatenate,zip(*parts))
    np.testing.assert_array_equal(x[:384,:,:2],x[384:,:,:2])
    random = np.random.default_rng(seed+200).normal(size=(25,p[0].size))/5
    doc = {}
    for side in range(4):
        a = np.rot90(x,side,axes=(1,2)).reshape(-1,25)
        _,(q,_,f) = forward(layer,p,a)
        h = layer.fields(q)[0]
        _,d,v = np.linalg.svd(h,full_matrices=False)
        span = pack((v.swapaxes(1,2)*(d>d[:,:1]*1e-10)[:,None,:])@v)
        for key,m in dict(pixel=a,edge=x[:,:,:2].reshape(len(a),10),random=a@random,
                          physical=f,fields=h.reshape(len(a),-1),span=span).items():
            errors = []
            for i,j in ((0,1),(0,3),(2,3)):
                train,test = slice(i*192,(i+1)*192),slice(j*192,(j+1)*192)
                e = decode(m[train],y[train],m[test])-y[test]
                errors.append(np.sqrt((e*e).mean(0)).tolist())
            doc.setdefault(key,[]).append(errors)
    return doc


def run(seed):
    start = process_time()
    i = (seed-861)//3
    rows,data = panel(i)
    x,aug,y,v,t,mask = [data[k] for k in ('x','aug','y','v','t','mask')]
    mean = x.mean(0)
    controls = {}
    for mode,width in [('mlp',20),('cnn',13)]:
        controls[mode] = head(aug-mean,y,v-mean,t,mask,mode,seed,width)
    banks = []
    for r in rows:
        if r['seed']==seed:
            w = r['w']
            layer = grid(setup(w,seed)[0])
            p = list(map(np.asarray,r['weights']))
            banks.append(dict(w=w,rho=association(layer,p,v,t,mask),
                              seam=transfer(layer,p,seed,186110+10*i)))
    return dict(seed=seed,banks=banks,controls=controls,cpu=process_time()-start)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        save('shift86_probe.json',dict(rows=list(pool.map(run,range(861,867)))))
