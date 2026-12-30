"""Four local ridge subspaces and one joint score per global ring+."""
import numpy as np
from . import hierarchy as h, interactions as m
from .tiles import split
from .model import sigmoid,head_grad

EPS = 1e-4
RIDGE = .1


def restrict(g):
    # (..., O, 196) -> (..., 4, 49, O), preserving global sample locations.
    return split(g.reshape(-1,196)).reshape(*g.shape[:-1],4,49).swapaxes(-3,-2).swapaxes(-2,-1)


def joint(n,e,geo):
    # n = G'P G, e = G'G. Missing mass EPS has zero fit.
    s = n/(e+EPS)
    total = e.sum(-2,keepdims=True)+EPS
    if geo:
        floor = .01
        f = np.log1p(s/floor)
        avg = (e*f).sum(-2,keepdims=True)/total
        scale = floor*np.exp(avg)
        score = scale-floor
        slope = 1/(floor+s)
    else:
        f = s
        avg = (e*f).sum(-2,keepdims=True)/total
        score,scale,slope = avg,1.,1.
    dn = scale*(e/(e+EPS))*slope/total
    de = scale*(f-avg)/total-dn*s
    return score.squeeze(-2),dn,de


def project(b,g):
    t = b.swapaxes(-1,-2)
    gram = t@b+RIDGE*np.eye(b.shape[-1])
    c = np.linalg.solve(gram,t@g)
    return b@c,c,gram


def fit_score(b,g,geo):
    p,c,a = project(b,g)
    n = np.sum(p*g,-2)
    e = np.sum(g*g,-2)
    s,dn,de = joint(n,e,geo)
    dg = 2*(p*dn[...,None,:]+g*de[...,None,:])
    return s,dg,(p,c,a,n,e,dn,de)


def mixed(b,g,cache,v,geo):
    # Hessian-vector products of S wrt G and B along a real field tangent v.
    p,c,a,n,e,dn,de = cache
    ct = np.linalg.solve(a,b.swapaxes(-1,-2)@v)
    pt = b@ct
    step = 1e-20j
    _,u,w = joint(n+step*2*np.sum(p*v,-2),e+step*2*np.sum(g*v,-2),geo)
    u,w = u.imag/step.imag,w.imag/step.imag
    d = dn[...,None,:]
    dg = 2*(pt*d+p*u[...,None,:]+v*de[...,None,:]+g*w[...,None,:])
    # Envelope derivative wrt B is 2 (G-PG) diag(dn) C'.
    db = 2*(((v-pt)*d+(g-p)*u[...,None,:])@c.swapaxes(-1,-2)
            +((g-p)*d)@ct.swapaxes(-1,-2))
    return db,dg


def setup(seed,geo,raw):
    layers,p = m.setup(seed,8,32,'mean')
    layers[1].geo,layers[1].raw = geo,raw
    return layers,p


def first_score(layers,p,x):
    first,last = layers
    q,c = h.adapt(first,p[0],p[1],split(x).reshape(-1,49))
    f,j = first.fields(q)
    b = f.reshape(len(x),4,8,49).swapaxes(-1,-2)
    norm = np.sqrt(EPS+(b*b).sum(-2,keepdims=True))
    if not last.raw:
        b = b/norm
    field,jac = last.fields(p[2])
    g = restrict(field)
    jac = restrict(jac.swapaxes(0,1))
    score,dg,cache = fit_score(b,g,last.geo)
    grad = np.einsum('btpo,dtpo->bod',dg,jac)
    return c,b,norm,j,g,jac,score,dg,cache,grad


def forward(layers,p,x):
    c,b,norm,j,g,jac,score,dg,cache,grad = first_score(layers,p,x)
    last = layers[1]
    z = p[2]+4*sigmoid(p[3])*grad
    features = last.features(z).reshape(len(x),-1)
    return features@p[-2]+p[-1],(c,z,features,b,norm,j,g,jac,score,dg,cache,grad)


def backward(layers,p,x,y):
    logits,(c,z,features,b,norm,j,g,jac,score,dg,cache,grad) = forward(layers,p,x)
    loss,delta,d = head_grad(layers[1],p[-2],logits,z,features,y)
    rate = sigmoid(p[3])
    du = (d*grad).sum(0)*4*rate*(1-rate)
    tangent = d*4*rate
    v = np.einsum('bod,dtpo->btpo',tangent,jac)
    db,hg = mixed(b,g,cache,v,layers[1].geo)
    dq = d.sum(0)+np.einsum('tpo,dtpo->od',hg.sum(0),jac)
    dj = np.einsum('btpo,bod->dtpo',dg,tangent)
    for i in range(6):
        u = p[2].astype(complex)
        u[:,i] += 1e-20j
        djac = restrict(layers[1].fields(u)[1].imag.swapaxes(0,1)/1e-20)
        dq[:,i] += (dj*djac).sum((0,1,2))
    if not layers[1].raw:
        db = (db-b*(db*b).sum(-2,keepdims=True))/norm
    df = db.swapaxes(-1,-2).reshape(-1,8,49)
    first,_ = h.vjp(layers[0],p[0],p[1],c,np.einsum('bip,bidp->bid',df,j))
    return loss,first+[dq,du,features.T@delta,delta.sum(0)]
