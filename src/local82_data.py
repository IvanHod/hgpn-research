"""Synthetic diagnostic targets, never used in the CE objective."""
import numpy as np
from .level import panel,split
from .edge_decode import geometry,quantities


def curves(seed,n,shift=0.):
    rng = np.random.default_rng(seed)
    pos,slope,bend,width,peak = rng.uniform(
        [-.85,-.33,-.16,.44,.7],[.85,.33,.16,.75,1.],(n,5)).T
    t = np.arange(-3,4)
    pos += shift
    y = pos[:,None]+slope[:,None]*t+.5*bend[:,None]*t**2
    x = peak[:,None,None]*np.exp(-.5*((t[:,None]-y[:,None,:])/width[:,None,None])**2)
    curvature = bend/(1+slope*slope)**1.5
    targets = np.column_stack([pos,slope,curvature,width,3.5-abs(y[:,-1])])
    return x.reshape(n,49),targets


def seams(seed,moved,n=128):
    x,_ = panel(seed,n,'mix',moved)
    # AA and BB cover every distinct active tile once.
    x = x.reshape(n,4,14,14)[:,[0,3]].reshape(-1,14,14)
    active,_,_,mu = geometry(x)
    v = split(x)[np.arange(len(x))[:,None],active].reshape(-1,49)
    vertical = active[:,1]-active[:,0]==2
    group = (2*vertical[:,None]+np.arange(2)).ravel()
    edge = v.reshape(-1,7,7).copy()
    edge[group>=2] = edge[group>=2].transpose(0,2,1)
    edge[group%2==0] = edge[group%2==0,:,::-1]
    return v,quantities(mu).reshape(-1,4),group,edge[:,:,:2].reshape(-1,14)
