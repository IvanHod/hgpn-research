"""Two tied half steps within the same global ring+ layer."""
import numpy as np
from . import subspace as s


def jac_tiles(j):
    return s.restrict(j.swapaxes(-3,-2))


def forward(layers,p,x):
    last = layers[1]
    initial = s.first_score(layers,p,x)
    rate = 2*s.sigmoid(p[3])
    q = p[2]+rate*initial[-1]
    field,j = last.fields(q)
    g,jac = s.restrict(field),jac_tiles(j)
    score,dg,cache = s.fit_score(initial[1],g,last.geo)
    grad = np.einsum('btpo,bdtpo->bod',dg,jac)
    z = q+rate*grad
    features = last.features(z).reshape(len(x),-1)
    return features@p[-2]+p[-1],(initial,q,g,jac,score,dg,cache,grad,z,features)


def backward(layers,p,x,y):
    logits,(initial,q,g,jac,_,dg,cache,grad,z,f) = forward(layers,p,x)
    c,b,norm,j,g0,jac0,_,dg0,cache0,grad0 = initial
    last = layers[1]
    loss,delta,d = s.head_grad(last,p[-2],logits,z,f,y)
    r = s.sigmoid(p[3])
    du = (d*grad).sum(0)
    # Chain rule for the second step. Differentiate the field Jacobian
    # along the incoming tangent using symmetry of the field Hessian.
    t = d*(2*r)
    v = np.einsum('bod,bdtpo->btpo',t,jac)
    db,hg = s.mixed(b,g,cache,v,last.geo)
    djac = jac_tiles(last.fields(q+1e-20j*t)[1].imag/1e-20)
    d = d+np.einsum('btpo,bdtpo->bod',hg,jac)+np.einsum('btpo,bdtpo->bod',dg,djac)
    du = (du+(d*grad0).sum(0))*2*r*(1-r)
    t = d*(2*r)
    db0,hg0 = s.mixed(b,g0,cache0,np.einsum('bod,dtpo->btpo',t,jac0),last.geo)
    dq = d.sum(0)+np.einsum('tpo,dtpo->od',hg0.sum(0),jac0)
    dj = np.einsum('btpo,bod->dtpo',dg0,t)
    for i in range(6):
        u = p[2].astype(complex)
        u[:,i] += 1e-20j
        dq[:,i] += (dj*jac_tiles(last.fields(u)[1].imag/1e-20)).sum((0,1,2))
    db += db0
    if not last.raw:
        db = (db-b*(db*b).sum(-2,keepdims=True))/norm
    df = db.swapaxes(-1,-2).reshape(-1,8,49)
    first,_ = s.h.vjp(layers[0],p[0],p[1],c,np.einsum('bip,bidp->bid',df,j))
    return loss,first+[dq,du,f.T@delta,delta.sum(0)]
