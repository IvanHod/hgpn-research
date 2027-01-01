"""Frozen representations and diagnostic boundary regression, cycle 81."""
import numpy as np
from .level import split
from .dual_run import pack,s
from .step_cross import first


def geometry(x):
    tiles = split(x)
    active = np.nonzero(tiles.any(-1))[1].reshape(len(x),2)
    pair = tiles[np.arange(len(x))[:,None],active].reshape(-1,2,7,7)
    vertical = active[:,1]-active[:,0]==2
    pair[vertical] = pair[vertical].swapaxes(-1,-2)
    pair[:,0] = pair[:,0,:,::-1].copy()
    edge = pair[:,:,:,:2]
    z = np.log(edge)
    mu = 3+.5*(z[:,:,2]-z[:,:,4])/(z[:,:,2]-2*z[:,:,3]+z[:,:,4])
    layout = 4*active[:,0]+active[:,1]
    return active,layout,edge,mu


def quantities(mu):
    t,u = mu[...,0],mu[...,1]
    slope = (t-u)*np.array([1.,-1.])
    return np.stack([t,u,1.5*t-.5*u,slope],-1)


def features(layers,p,x):
    active,_,edge,_ = geometry(x)
    idx = np.arange(len(x))[:,None],active
    _,cache = s.forward(layers,p,x)
    _,z,_,b,norm,_,_,_,score,*_ = cache
    h = (b*norm)[idx]
    b = b[idx]
    u,d,_ = np.linalg.svd(b,full_matrices=False)
    keep = d>1e-10*d[...,:1]
    u *= keep[...,None,:]
    ridge = s.project(b,np.eye(49))[0]
    fields = s.restrict(layers[1].fields(z)[0])[idx]
    def shared(a):
        return np.broadcast_to(a[:,None],(len(a),2,*a.shape[1:]))
    rep = dict(pixel=split(x)[idx],edge=edge,delta=first(layers[0],p,x)['delta'][idx],
               H=h,span=pack(u@u.swapaxes(-1,-2)),ridge=pack(ridge),
               score=shared(score),step=shared(z-p[2]),G=fields)
    return {k:v.reshape(len(x),2,-1) for k,v in rep.items()},d


def decode(a,y,b,penalty=.01):
    center = a.mean(0)
    a = a-center
    gram = a@a.T
    lam = penalty*max(np.trace(gram)/len(gram),1e-12)
    w = a.T@np.linalg.solve(gram+lam*np.eye(len(a)),y-y.mean(0))
    return (b-center)@w+y.mean(0)


def predict(v,layout,target,train,test,penalty=.01):
    out = np.full_like(target,np.nan)
    for group in np.unique(layout):
        a = (layout==group)&train
        b = (layout==group)&test
        for j in range(2):
            out[b,j] = decode(v[a,j],target[a,j],v[b,j],penalty)
    assert np.isfinite(out[test]).all()
    return out[test]
