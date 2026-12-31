"""Blind transfer of global ring+ templates to a held-out quadrant."""
import itertools
import numpy as np
from . import subspace as s
from .shapes import sample,render
from .tiles import split

PERMS = np.array(list(itertools.permutations(range(4))))


def panels(seed,n=24):
    rows = sample(1200,seed)
    for label in (0,2):
        tiles = split(render(rows[rows[:,0]==label],14))
        yield label,'natural',tiles[:n]
        subset = tiles[n:]
        selected = subset[subset.sum(-1).min(1)>=1][:n]
        assert len(selected)==n
        yield label,'matched',selected
        # Historical confounded control only. The shared minimum leaks a
        # per-image identifier in blind pair assignment (cycle 66).
        # Same mass per tile makes the image centroid permutation-invariant.
        mass = selected.sum(-1,keepdims=True)
        yield label,'equal',selected*(mass.min(1,keepdims=True)/mass)


def bank(layers,p,tiles):
    q,_ = s.h.adapt(layers[0],p[0],p[1],tiles.reshape(-1,49))
    b = layers[0].fields(q)[0].reshape(-1,4,8,49).swapaxes(-1,-2)
    return b/np.sqrt(s.EPS+np.square(b).sum(-2,keepdims=True))


def adapt(layers,p,b,visible):
    # The caller supplies only visible banks. Both energy normalization
    # and the spatial derivatives exclude the held-out support.
    last = layers[1]
    field,j = last.fields(p[2])
    g = s.restrict(field)[visible]
    jac = s.restrict(j.swapaxes(0,1))[:,visible]
    start,dg,_ = s.fit_score(b,g,True)
    grad = np.einsum('btpo,dtpo->bod',dg,jac)
    q = p[2]+4*s.sigmoid(p[3])*grad
    updated = s.restrict(last.fields(q)[0])
    end = s.fit_score(b,updated[:,visible],True)[0]
    return start,end,updated


def rank(scores):
    diff = scores[:,:1]-scores[:,1:]
    return ((diff>1e-12)+.5*(np.abs(diff)<=1e-12)).mean(1)


def compare(layers,p,tiles):
    b = bank(layers,p,tiles)
    n = len(b)
    full = b[:,PERMS].reshape(-1,4,49,8)
    start,end,_ = adapt(layers,p,full,np.arange(4))
    out = {}
    for key,values in [('initial',start),('adapted',end)]:
        for name,agg in [('mean',np.mean),('best',np.max)]:
            out[key+'_'+name] = rank(agg(values,axis=1).reshape(n,24))
    return out


def blind(layers,p,tiles,hold):
    b = bank(layers,p,tiles)
    visible = np.delete(np.arange(4),hold)
    perms = PERMS[PERMS[:,hold]==hold][:,visible]
    context = b[:,perms].reshape(-1,3,49,8)
    start,end,updated = adapt(layers,p,context,visible)
    original = s.restrict(layers[1].fields(p[2])[0])[hold]
    target = b[:,hold]
    out = dict(present=tiles[:,hold].sum(-1)>0)
    for stage,fit,g in [('initial',start,np.broadcast_to(original,updated[:,hold].shape)),
                        ('adapted',end,updated[:,hold])]:
        winner = fit.argmax(-1)
        field = g.reshape(len(b),6,49,32)
        energy = np.square(field).sum(-2)
        pred = s.project(target[:,None],field)[0]
        score = (pred*field).sum(-2)/(energy+s.EPS)
        chosen = np.take_along_axis(score,winner.reshape(-1,6,1),axis=2)[...,0]
        for name,a in [('mean',score.mean(-1)),('best',chosen)]:
            key = stage+'_'+name
            out[key] = rank(a)
            out[key+'_gap'] = a[:,0]-a[:,1:].mean(1)
            out[key+'_value'] = a[:,0]
        out[stage+'_id'] = winner.reshape(-1,6)[:,0]
        out[stage+'_energy'] = np.take_along_axis(energy[:,0],out[stage+'_id'][:,None],1)[:,0]
    return out
