"""Diagnostic edge decoding only. No feedback into HGPN."""
import numpy as np
from .transfer import s,split,render,sample,adapt
from .transfer_pair import assignment

GRID = np.arange(49).reshape(7,7)
EDGES = np.stack([GRID[:,0],GRID[:,-1],GRID[0],GRID[-1]])
BORDER = np.unique(EDGES)
INDEX = np.searchsorted(BORDER,EDGES)
PROBES = np.linalg.qr(np.random.default_rng(65).normal(size=(49,8)))[0]
TRI = np.triu_indices(49)


def training():
    return split(render(sample(250,165000),14))


def fields(layers,p,x):
    q,_ = s.h.adapt(layers[0],p[0],p[1],x.reshape(-1,49))
    raw = layers[0].fields(q)[0].swapaxes(1,2)
    return raw,raw/np.sqrt(s.EPS+(raw**2).sum(1,keepdims=True))


def operators(b):
    u,d,_ = np.linalg.svd(b,full_matrices=False)
    keep = d>1e-10*d[:,:1]
    exact = (u*keep[:,None,:])@u.swapaxes(1,2)
    ridge = s.project(b,np.eye(49))[0]
    return exact,ridge,keep.sum(1)


def features(raw,b,exact,ridge):
    yield 'raw',raw.reshape(len(b),-1)
    yield 'unit',b.reshape(len(b),-1)
    for name,op in [('svd',exact),('ridge',ridge)]:
        yield name+'8',(op@PROBES).reshape(len(b),-1)
        yield name,op[:,TRI[0],TRI[1]]


def fit(layers,p,x):
    raw,b = fields(layers,p,x)
    exact,ridge,_ = operators(b)
    y = x.reshape(-1,49)[:,BORDER]
    params = {}
    for name,f in features(raw,b,exact,ridge):
        center = f.mean(0)
        z = f-center
        gram = z.T@z
        lam = .01*np.trace(gram)/len(gram)
        w = np.linalg.solve(gram+lam*np.eye(len(gram)),z.T@(y-y.mean(0)))
        params[name] = (w,y.mean(0)-center@w)
    return params


def neighbors(edges,h):
    r,c = divmod(h,2)
    a = np.stack([edges[:,h^1,c],edges[:,h^2,2+r]],1)
    b = np.stack([edges[:,h,1-c],edges[:,h,3-r]],1)
    return a,b


def seam(edges,h,reverse=False):
    a,b = neighbors(edges,h)
    if reverse:
        b = b[:,:,::-1]
    err = a.reshape(-1,2,1,14)-b.reshape(-1,1,2,14)
    return assignment(-np.square(err).mean(-1))


def winner(layers,p,visible_b,h):
    visible = np.delete(np.arange(4),h)
    _,scores,updated = adapt(layers,p,visible_b,visible)
    return updated[np.arange(len(scores)),h,:,scores.argmax(1)]


def score(field,op,idx):
    # Restrict the full operator to a zero-extended boundary query.
    g = np.zeros_like(field)
    g[:,idx] = field[:,idx]
    g = g.reshape(-1,2,1,49,1)
    target = op.reshape(-1,1,2,49,49)
    values = (g*(target@g)).sum((-2,-1))/((g*g).sum((-2,-1))+s.EPS)
    return assignment(values)


def global_scores(layers,p,b,exact,ridge,h):
    v = np.delete(np.arange(4),h)
    field = winner(layers,p,b[:,v],h)
    r,c = divmod(h,2)
    idx = np.unique(EDGES[[1-c,3-r]])
    result = {}
    for name,op in [('svd',exact),('ridge',ridge)]:
        for region,points in [('full',np.arange(49)),('edge',idx)]:
            result[name+'_'+region] = score(field,op[:,h],points)
    return result


def measure(layers,p,params,x):
    raw,b = fields(layers,p,x)
    exact,ridge,rank = operators(b)
    truth = x[:,:,BORDER]
    result = {}
    errors = {}
    for name,f in features(raw,b,exact,ridge):
        w,bias = params[name]
        pred = (f@w+bias).reshape(truth.shape)
        errors[name] = np.mean((pred-truth)**2)
        for reverse in (True,False):
            result[name+('_rev' if reverse else '')] = np.stack(
                [seam(pred[:,:,INDEX],h,reverse) for h in range(4)],1)
    edges = truth[:,:,INDEX]
    result['pixel'] = np.stack([seam(edges,h) for h in range(4)],1)
    # A pair is supported if both original seams have signal on each side.
    result['supported'] = np.stack([np.logical_and.reduce(
        [a.sum((1,2))>0 for a in neighbors(edges,h)]).reshape(-1,2).all(1) for h in range(4)],1)
    ds = [global_scores(layers,p,b.reshape(-1,4,49,8),exact.reshape(-1,4,49,49),
                        ridge.reshape(-1,4,49,49),h) for h in range(4)]
    for key in ds[0]:
        result[key] = np.stack([d[key] for d in ds],1)
    return dict(mse=errors,min_rank=int(rank.min()),data={k:v.tolist() for k,v in result.items()})
