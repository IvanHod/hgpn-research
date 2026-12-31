"""Grid least squares and continuation to the two interior edges."""
import numpy as np
from .common_cut import sample,s
from .transfer_run import model,seeds,save


def interior(edge,h):
    r,c = divmod(h,2)
    return np.concatenate([edge[...,1-c,:,:],edge[...,3-r,:,:]],axis=-2)


def local(layers,p,x):
    layer = layers[0]
    q = s.h.adapt(layer,p[0],p[1],x.reshape(-1,49))[0].reshape(len(x),4,8,6)
    grid = layer.fields(q)[0].swapaxes(-1,-2)
    edge = np.stack([interior(sample(layer,q[:,h]),h) for h in range(4)],1)
    return normalize(grid,edge)


def normalize(grid,edge):
    norm = np.sqrt(s.EPS+(grid*grid).sum(-2,keepdims=True))
    return grid/norm,edge/norm


def maps(b):
    u,d,vt = np.linalg.svd(b,full_matrices=False)
    keep = d>1e-10*d[...,:1]
    factor = np.divide(1.,d,out=np.zeros_like(d),where=keep)
    svd = (vt.swapaxes(-1,-2)*factor[...,None,:])@u.swapaxes(-1,-2)
    _,ridge,a = s.project(b,np.eye(49))
    return (svd,ridge),keep.sum(-1),np.linalg.cond(a),d


def norm2(x):
    return np.square(x).sum(-2)


def relative(actual,target):
    return np.sqrt(norm2(actual-target)/np.maximum(norm2(target),1e-14))


def restrict(layer,q):
    grid = s.restrict(layer.fields(q)[0])
    edge = np.stack([interior(sample(layer,q,tile=h),h) for h in range(4)],axis=-3)
    return grid,edge


def planted(layers,p,phase):
    # cos(t-a)+cos(t+a) = 2*cos(a)*cos(t). Same restrictions on and off grid.
    layer = layers[1]
    q = p[2]
    bank = q[(np.arange(32)[:,None]+np.arange(7))%32]
    bank = np.concatenate([bank[:,:1],bank],1)
    bank[:,0,1] += phase
    bank[:,1,1] -= phase
    b,e = normalize(*restrict(layer,bank))
    grid,edge = restrict(layer,q[:,None])
    return b,e,grid,edge


def check(seed):
    layers,p = model('init',seed)
    out = {}
    for case,phase in [('known',.6),('near',np.pi/2-1e-7),('opposite',np.pi/2)]:
        b,e,g,t = planted(layers,p,phase)
        ops,rank,cond,d = maps(b)
        row = dict(rank_min=int(rank.min()),rank_max=int(rank.max()),
                   cond_max=cond.max(),min_sigma=d.min())
        for kind,m in zip(('svd','ridge'),ops):
            coeff = m@g
            grid,cut = relative(b@coeff,g),relative(e@coeff,t)
            wrong = relative(np.roll(b,1,axis=1)@(np.roll(m,1,axis=1)@g),g)
            row[kind] = dict(grid=grid.mean(),grid_max=grid.max(),cut=cut.mean(),
                             cut_max=cut.max(),wrong_grid=wrong.mean(),
                             max_gain=np.linalg.norm(m,ord=2,axis=(-2,-1)).max(),
                             coeff_max=np.sqrt(norm2(coeff)).max())
        out[case] = row
    return out


if __name__=='__main__':
    result = [dict(seed=seed,**check(seed)) for seed in seeds]
    save('residual_positive.json',result)
    print(result[0])
