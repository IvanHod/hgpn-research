"""Blind pair assignment from spatial traces of the same global function."""
import numpy as np
from .transfer import s,adapt,bank
from .transfer_pair import assignment
from .edge_probe import EDGES,neighbors,seam


def prepare(layers,p,b,h):
    visible = np.delete(np.arange(4),h)
    start,end,g = adapt(layers,p,b[:,visible],visible)
    g0 = np.broadcast_to(s.restrict(layers[1].fields(p[2])[0]),g.shape)
    return [(start.argmax(1),g0),(end.argmax(1),g)]


def traces(op,g,h):
    # Each context supplies its own G for BOTH candidate targets.
    n = len(g)
    m = g.shape[-1]
    r,c = divmod(h,2)
    left = np.stack([(op[:,h^1]@g[:,h^1])[:,EDGES[c]],
                     (op[:,h^2]@g[:,h^2])[:,EDGES[2+r]]],1)
    target = op[:,h].reshape(-1,1,2,49,49)
    query = g[:,h].reshape(-1,2,1,49,m)
    projected = (target@query).reshape(n,2,49,m)
    right = projected[:,:,EDGES[[1-c,3-r]]]
    return left[:,None],right,projected


def evaluate(op,g,h,winner):
    a,b,pg = traces(op,g,h)
    norm = np.sqrt((g*g).sum((1,2))+s.EPS)[:,None,None,None,:]
    a,b = a/norm,b/norm
    # Normalize by global energy only. Weak local traces stay weak.
    def distance(u,v):
        return -np.square(u-v).sum((2,3))
    gh = g[:,None,h]
    values = dict(full=(gh*pg).sum(2)/((gh*gh).sum(2)+s.EPS),
                  trace=distance(a,b),
                  reverse=distance(a,b[:,:,:,::-1]),
                  mismatch=distance(a,np.roll(b,1,axis=-1)),
                  magnitude=distance(np.linalg.norm(a,axis=3,keepdims=True),
                                     np.linalg.norm(b,axis=3,keepdims=True)))
    result = {}
    for key,v in values.items():
        chosen = np.take_along_axis(v,winner[:,None,None],axis=-1)[...,0]
        for kind,scores in [('one',chosen),('all',v.mean(-1))]:
            result[key+'_'+kind] = assignment(scores.reshape(-1,2,2))
    return result


def measure(layers,p,x):
    b = bank(layers,p,x)
    op = s.project(b,np.eye(49))[0]
    rows = []
    for h in range(4):
        edges = x[:,:,EDGES]
        left,right = neighbors(edges,h)
        supported = ((left.sum((1,2))>0)&(right.sum((1,2))>0)).reshape(-1,2).all(1)
        row = dict(pixel=seam(edges,h),supported=supported)
        for stage,(idx,g) in zip(('before','after'),prepare(layers,p,b,h)):
            for k,v in evaluate(op,g,h,idx).items():
                row[stage+'_'+k] = v
        rows.append(row)
    return {k:np.stack([r[k] for r in rows],1) for k in rows[0]}
