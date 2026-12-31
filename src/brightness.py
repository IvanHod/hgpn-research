"""Separate Gaussian smoothing, normalization and rank substitution."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .bend_rank import ranked
from .rank_radius import pairs
from .bend_check import ordinary

TEMPLATE = 1/(1+np.exp((np.arange(196)-25.5)/5))
MODES = ('raw','blur','mass','rank_only','joint')


def tie_average(x):
    # Equal raw intensities, including the entire background, receive
    # the mean of the template levels for their occupied ranks.
    a = x.reshape(-1,196)
    out = np.empty_like(a,dtype=float)
    for row,z in zip(a,out):
        _,idx,n = np.unique(-row,return_inverse=True,return_counts=True)
        levels = np.add.reduceat(TEMPLATE,np.r_[0,n.cumsum()[:-1]])/n
        z[:] = levels[idx]
    return out.reshape(x.shape)


def transform(x):
    blur = gaussian_filter(x.reshape(-1,14,14),(0,.65,.65),mode='constant',radius=13).reshape(x.shape)
    mass = blur.sum((-1,-2),keepdims=True)
    scale = np.divide(TEMPLATE.sum(),mass,out=np.zeros_like(mass),where=mass>0)
    return dict(raw=x,blur=blur,mass=blur*scale,rank_only=tie_average(x),joint=ranked(x))


def panels(group,base):
    def panel(i):
        if group=='ordinary':
            return ordinary(i)
        x,_,y = pairs(i,include_raw=True,match_raw=group=='raw')
        return x,y
    x,y = map(np.stack,zip(*(panel(i) for i in range(base,base+5))))
    modes = transform(x)
    for a in modes.values():
        assert len({v.tobytes() for v in a.reshape(-1,196)}) == 1280
    return modes,y
