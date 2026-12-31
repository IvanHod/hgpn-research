"""Continue each fitted local function to its physical boundary."""
from copy import copy
import numpy as np
from .trace_match import EDGES,prepare,s,assignment,neighbors

STEP = np.sqrt(2)/7


def coordinates(offset=0.,tile=None):
    # Positive offset goes inward in local pixels. L,R,T,B in EDGES order.
    u = (np.arange(7)-3)*STEP
    v = np.full(7,1/np.sqrt(2)-offset*STEP)
    x,y = np.stack([-v,v,u,u]),np.stack([u,u,-v,v])
    if tile is not None:
        r,c = divmod(tile,2)
        x,y = x/2+(2*c-1)/np.sqrt(8),y/2+(2*r-1)/np.sqrt(8)
    return x,y


def sample(layer,q,offset=0.,tile=None):
    layer = copy(layer)
    x,y = coordinates(offset,tile)
    layer.x,layer.y = x.ravel(),y.ravel()
    layer.r = np.hypot(layer.x,layer.y)
    layer.t = np.arctan2(layer.y,layer.x)
    return layer.fields(q)[0].swapaxes(-1,-2).reshape(*q.shape[:-2],4,7,q.shape[-2])


def operators(layers,p,x):
    local = layers[0]
    q = s.h.adapt(local,p[0],p[1],x.reshape(-1,49))[0].reshape(len(x),4,8,6)
    raw = local.fields(q)[0].swapaxes(-1,-2)
    norm = np.sqrt(s.EPS+(raw*raw).sum(-2,keepdims=True))
    b = raw/norm
    # Map grid queries to coefficients once, without explicit inversion.
    _,coeff,_ = s.project(b,np.eye(49))
    analytic = sample(local,q)/norm[...,None,:]
    center = b[:,:,EDGES]
    inside = b[:,:,EDGES+np.array([1,-1,7,-7])[:,None]]
    values = np.stack([center,analytic,1.5*center-.5*inside],2)
    return b,values@coeff[:,:,None,None]


def sides(op,g,h):
    n = len(g)
    r,c = divmod(h,2)
    a = np.stack([op[:,h^1,:,c]@g[:,None,h^1],
                  op[:,h^2,:,2+r]@g[:,None,h^2]],2)
    target = np.stack([op[:,h,:,1-c],op[:,h,:,3-r]],2)
    b = target.reshape(-1,1,2,3,2,7,49)@g[:,h].reshape(-1,2,1,1,1,49,32)
    return a[:,None],b.reshape(n,2,3,2,7,32)


def scores(op,g,h,winner):
    a,b = sides(op,g,h)
    energy = (g*g).sum((1,2))+s.EPS
    values = -np.square(a-b).sum((3,4))/energy[:,None,None]
    reverse = -np.square(a[:,:,1]-b[:,:,1,:,::-1]).sum((2,3))/energy[:,None]
    result = {}
    for name,v in zip(('center','cut','extrap','reverse'),[*values.transpose(2,0,1,3),reverse]):
        chosen = np.take_along_axis(v,winner[:,None,None],axis=-1)[...,0]
        result[name+'_one'] = assignment(chosen.reshape(-1,2,2))
        result[name+'_all'] = assignment(v.mean(-1).reshape(-1,2,2))
    return result


def measure(layers,p,x,exchange=False):
    b,op = operators(layers,p,x)
    if exchange:
        mass = x.sum(-1,keepdims=True)
        alt = operators(layers,p,x*(mass[np.arange(len(x))^1]/mass))[1]
    rows = []
    for h in range(4):
        left,right = neighbors(x[:,:,EDGES],h)
        d = dict(supported=((left.sum((1,2))>0)&(right.sum((1,2))>0)).reshape(-1,2).all(1))
        for stage,(idx,g) in zip(('before','after'),prepare(layers,p,b,h)):
            for k,v in scores(op,g,h,idx).items():
                d[stage+'_'+k] = v
        if exchange:
            swapped = op.copy()
            swapped[:,h] = alt[:,h]
            d['swap'] = scores(swapped,g,h,idx)['cut_all']
        rows.append(d)
    return {k:np.stack([r[k] for r in rows],axis=1) for k in rows[0]}
