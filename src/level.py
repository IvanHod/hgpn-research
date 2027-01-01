"""Balanced seams with identical transverse profiles within each tile."""
import numpy as np
from .seam import audit,split,save
from .seam_side import side


def panel(seed,n,kind,shuffle=False):
    rng = np.random.default_rng(seed)
    distant = np.random.default_rng(seed+10000)
    images = []
    for i in range(n):
        tangent = (i%2==1) if kind=='mix' else kind=='tangent'
        mid = rng.uniform(2.45,3.55)
        sigma = rng.uniform(.48,.72)
        peak = rng.uniform(.73,1.)
        h = rng.uniform(.95,1.45)
        a,b = (h/3,h) if tangent else (h,h)
        parts = []
        for j in range(2):
            c = rng.uniform(.32,.92)
            # Distances .5 and 1.5 from the join determine value and slope.
            offsets = np.array([a,b,c,0,-c,-b,-a])
            order = distant.permutation(5) if shuffle else np.arange(5)
            offsets[2:] = offsets[2:][order]
            if tangent and j==0:
                offsets = -offsets
            if j==0:
                offsets = offsets[::-1]
            y = mid+np.array([-1,1])[:,None]*offsets
            parts.append(peak*np.exp(-.5*((np.arange(7)[:,None]-y[:,None,:])/sigma)**2))
        for left,right in ((0,0),(0,1),(1,0),(1,1)):
            z = np.zeros((14,14))
            start = 7*((i//2)%2)
            z[start:start+7] = np.column_stack([parts[0][left],parts[1][right]])
            images.append(z.T if (i//4)%2 else z)
    return np.stack(images),np.tile([1,0,0,1],n)


def data(base):
    return {key:panel(base+i,n,kind) for i,(key,n,kind) in enumerate([
        ('train',100,'mix'),('val',50,'mix'),('test',100,'gap'),
        ('near',100,'mix'),('tangent',100,'tangent')])}


def check(ds):
    report = audit(ds)
    for key,(x,y) in ds.items():
        profiles,decisions = [],[]
        for tiles in split(x):
            i,j = np.flatnonzero(tiles.any(1))
            pair = tiles[[i,j]].reshape(2,7,7)
            if j-i==2:
                pair = pair.transpose(0,2,1)
            profiles.append(pair.sum(-1))
            # Peak coordinate from the discrete second difference of log intensities.
            z = np.log(pair)
            mu = 3+.5*(z[:,2]-z[:,4])/(z[:,2]-2*z[:,3]+z[:,4])
            left,right = mu[0,::-1],mu[1]
            slope_l,slope_r = left[0]-left[1],right[1]-right[0]
            gap = left[0]+.5*slope_l-right[0]+.5*slope_r
            decisions.append(abs(gap)+abs(slope_l-slope_r)<1e-7)
        p = np.array(profiles)
        mass = p.sum(-1)
        center = p@np.arange(7)/mass
        spread = (p@np.arange(7)**2)/mass-center**2
        row = report[key]
        for name,v in [('profile',p),('mass',mass),('center',center),('variance',spread)]:
            row[name] = np.ptp(v.reshape(-1,4,*v.shape[1:]),axis=1).max()
            assert row[name]<1e-11
        row['side'] = ((side(x)>0)==y).mean()
        row['boundary'] = (np.array(decisions)==y).mean()
        assert row['side']==.5 and row['boundary']==1.
    return report


if __name__=='__main__':
    save('level_balance.json',{str(b):check(data(b)) for b in (180011,180051)})
