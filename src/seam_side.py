"""No fitting. Compare the transverse centroids of the two nonempty tiles."""
import numpy as np
from .seam import split,panel,save


def side(x):
    tiles = split(x)
    scores = []
    for a in tiles:
        i,j = np.flatnonzero(a.any(1))
        u = a[[i,j]].reshape(2,7,7)
        mass = u.sum(2 if j-i==1 else 1)
        offsets = (mass@np.arange(-3,4))/mass.sum(1)
        scores.append(offsets.prod())
    return np.array(scores)


if __name__=='__main__':
    d = {}
    for base in (179091,179101):
        for i,k in enumerate(('gap','near','tangent')):
            x,y = panel(base+i,100,k)
            pred = side(x)>0
            d[str(base+i)] = dict(kind=k,accuracy=(pred==y).mean(),
                                  cm=np.bincount(y*2+pred,minlength=4).reshape(2,2).tolist())
    print(d)
    save('seam_side.json',d)
