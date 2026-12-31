"""First-layer interventions between two equal-mass versions of the same image."""
import numpy as np
from .rank_probe import s
from .tiles import split


def components(delta, jac=None):
    # Normalize either in parameter coordinates or by the linearized field norm.
    v = delta if jac is None else np.einsum('btid,idp->btip',delta,jac)
    length = np.linalg.norm(v,axis=-1,keepdims=True)
    direction = np.divide(delta,length,out=np.zeros_like(delta),where=length>1e-12)
    return length,direction


def cross(a,b,jac=None):
    la,ua = components(a,jac)
    lb,ub = components(b,jac)
    # If either direction is undefined, skip the exchange for this harmonic.
    ok = (la>1e-12)&(lb>1e-12)
    return dict(M=a,L=np.where(ok,lb*ua,a),D=np.where(ok,la*ub,b),R=b),ok


def first(layer,p,x):
    tiles = split(x)
    fields,jac = layer.fields(p[0])
    response = tiles@fields.T
    corr = (tiles@jac.reshape(48,49).T).reshape(len(x),4,8,6)
    delta = 1.2*s.sigmoid(p[1])*corr
    return dict(pixel=tiles,response=response,corr=corr,delta=delta)


def downstream(layers,p,delta):
    h = layers[0].fields(p[0]+delta)[0]
    b = (h/np.sqrt(s.EPS+(h*h).sum(-1,keepdims=True))).swapaxes(-1,-2)
    field,jac = layers[1].fields(p[2])
    g = s.restrict(field)
    _,dg,_ = s.fit_score(b,g,True)
    grad = np.einsum('btpo,dtpo->bod',dg,s.restrict(jac.swapaxes(0,1)))
    return h,p[2]+4*s.sigmoid(p[3])*grad


def effects(mm,l,d,rr):
    # L uses rank length and mass direction, D the converse.
    return dict(total=rr-mm,length=(l-mm+rr-d)/2,direction=(d-mm+rr-l)/2,
                interaction=rr-l-d+mm)
