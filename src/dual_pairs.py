"""Disjoint arc/angle pairs close in both raw and ranked mean radius."""
import numpy as np
from scipy.spatial import cKDTree
from .rank_radius import radial, ranked, sample, render
from .bend_check import ordinary
from .run import save


def radii(x):
    return np.stack([radial(x),radial(ranked(x))],axis=-1)


def matched(seed):
    rows = sample(1536,seed)
    x = render(rows[np.isin(rows[:,0],[1,2])],14)
    labels = rows[np.isin(rows[:,0],[1,2]),0]
    a,b = [np.flatnonzero(labels==k) for k in (2,1)]
    r = radii(x)
    dist,ix = cKDTree(r[b]).query(r[a],k=8)
    used = set()
    groups = [[] for _ in range(4)]
    for n in dist.ravel().argsort():
        i,j = divmod(n,8)
        u,v = a[i],b[ix[i,j]]
        if u in used or v in used:
            continue
        diff = r[u]-r[v]
        if np.any(diff==0):
            continue
        groups[int(diff[0]>0)+2*int(diff[1]>0)].append((u,v))
        used.update((u,v))
    counts = list(map(len,groups))
    assert min(counts)>=32,counts
    pairs = np.array([g[:32] for g in groups]).reshape(128,2)
    pairs[::2] = pairs[::2,::-1].copy()
    np.random.default_rng(seed+3000).shuffle(pairs)
    assert len(np.unique(pairs))==256
    return x[pairs],labels[pairs[:,0]]-labels[pairs[:,1]],counts


def dataset(base,control=False):
    xs,ys,counts = [],[],[]
    for seed in range(base,base+5):
        x,y,n = (*ordinary(seed),[]) if control else matched(seed)
        xs.append(x)
        ys.append(y)
        counts.append(n)
    x,y = np.stack(xs),np.stack(ys)
    r = radii(x)
    d = (r[:,:,0]-r[:,:,1])*y[...,None]
    if not control:
        index = (d[...,0]>0)*1+(d[...,1]>0)*2+(y>0)*4
        assert all(np.all(np.bincount(a,minlength=8)==16) for a in index)
    return x,y,d,dict(base=base,available=counts,positive=(d>0).mean(1).tolist(),
                      mean=d.mean(1).tolist(),max_abs=abs(d).max(1).tolist(),
                      abs_mean=abs(d).mean(1).tolist())


if __name__=='__main__':
    report = {}
    for base in [178011,178051]:
        for control in [False,True]:
            start = base+10*control
            doc = dataset(start,control)[-1]
            report[str(start)] = doc
            print(start,np.min(doc['available']) if not control else '-',
                  np.max(doc['max_abs'],0),np.mean(doc['abs_mean'],0),np.mean(doc['positive'],0))
    save('dual_balance.json',report)
