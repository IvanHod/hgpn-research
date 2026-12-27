"""One shared 7x7 ring+ bank followed optionally by eight global fields."""
import numpy as np
from .carriers import Carrier, start
from .model import sigmoid, head_grad
from .tiles import split, lift


def setup(depth,seed):
    first,p = start('ring_center',seed)
    layers = [first]
    params = [p[0], np.zeros_like(p[0])]
    if depth==2:
        second = Carrier('ring_center')
        axis = ((np.arange(14)+.5)/7-1)/np.sqrt(2)
        y,x = np.meshgrid(axis,axis,indexing='ij')
        second.x,second.y = x.ravel(),y.ravel()
        second.r = np.hypot(second.x,second.y)
        second.t = np.arctan2(second.y,second.x)
        second.orders = np.tile(second.orders,(2,1))
        layers.append(second)
        q = np.vstack([start('ring_center',seed+i)[1][0] for i in (1000,2000)])
        u = (np.arange(8)+.5)/8
        q[:,5] = np.log(u/(1-u))
        params.extend([q,np.zeros_like(q)])
    elif depth!=1:
        raise ValueError(depth)
    rng = np.random.default_rng(seed+3000)
    params.extend([rng.normal(0,.2,(96 if depth==1 else 48,4)),np.zeros(4)])
    return layers,params


def adapt(layer,q,u,x):
    j = layer.fields(q)[1].reshape(q.size,-1)
    corr = (x @ j.T).reshape(len(x),*q.shape)
    return q+1.2*sigmoid(u)*corr,(x,corr,j)


def vjp(layer,q,u,cache,d):
    x,corr,j = cache
    s = sigmoid(u)
    dc = d*(1.2*s)
    du = (d*corr).sum(0)*1.2*s*(1-s)
    flat = dc.reshape(len(x),-1)
    dj = (flat.T @ x).reshape(*q.shape,-1)
    dq = d.sum(0)
    for i in range(q.shape[1]):
        z = q.astype(complex)
        z[:,i] += 1e-20j
        dq[:,i] += (dj*layer.fields(z)[1].imag/1e-20).sum((1,2))
    return [dq,du],flat @ j


def channels(logits):
    a = np.exp(logits-logits.max())
    return a/a.sum()


def merge(h,weights=None):
    # Average four fields within each tile, then stitch disjoint supports.
    values = h.mean(2) if weights is None else (h*weights[None,None,:,None]).sum(2)
    return values.reshape(-1,2,2,7,7).transpose(0,1,3,2,4).reshape(-1,196)


def forward(layers,p,x):
    a,c1 = adapt(layers[0],p[0],p[1],split(x).reshape(-1,49))
    c2 = jac = None
    if len(layers)==2:
        h,jac = layers[0].fields(a)
        weights = channels(p[4]) if len(p)==7 else None
        z,c2 = adapt(layers[1],p[2],p[3],merge(h.reshape(-1,4,4,49),weights))
        if weights is not None:
            jac = (jac,h,weights)
    else:
        z = a.reshape(-1,16,6)
    f = layers[-1].features(z).reshape(len(x),-1)
    return f @ p[-2]+p[-1],(z,f,c1,c2,jac)


def backward(layers,p,x,y):
    logits,(z,f,c1,c2,jac) = forward(layers,p,x)
    loss,delta,d = head_grad(layers[-1],p[-2],logits,z,f,y)
    grads = [f.T @ delta,delta.sum(0)]
    if len(layers)==2:
        second,dx = vjp(layers[1],p[2],p[3],c2,d)
        grads = second+grads
        tile_grad = split(dx).reshape(-1,49)
        if len(p)==7:
            jac,h,weights = jac
            dw = np.einsum('bhk,bk->h',h,tile_grad)
            grads.insert(2,weights*(dw-weights@dw))
        else:
            weights = np.full(4,.25)
        d = np.einsum('bhdk,bk->bhd',jac,tile_grad)*weights[None,:,None]
    first,_ = vjp(layers[0],p[0],p[1],c1,d.reshape(-1,4,6))
    return loss,first+grads
