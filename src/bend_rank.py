"""Common histogram applied independently to each image, without pair statistics."""
import numpy as np
from scipy.ndimage import gaussian_filter, label
from .bend import dataset, fixed_area, hit
from .run import save


def ranked(x):
    a = x.reshape(-1,14,14)
    smooth = gaussian_filter(a,(0,.65,.65),mode='constant',radius=13)
    rank = (-smooth.reshape(len(a),196)).argsort(axis=1).argsort(axis=1)
    template = 1/(1+np.exp((np.arange(196)-25.5)/5))
    return template[rank].reshape(x.shape)


def connected(x):
    return np.array([label(a>.5,structure=np.ones((3,3)))[1] == 1
                     for a in x.reshape(-1,14,14)]).reshape(x.shape[:-2])


def matched(seed):
    raw,y = dataset(64,seed)
    return ranked(raw).reshape(128,2,14,14),np.tile(y,2)


if __name__ == '__main__':
    report = {}
    for i in range(172001,172006):
        raw,y = dataset(64,i)
        for name,x in [('raw',raw),('binary',fixed_area(raw,i+100)),('rank',ranked(raw))]:
            h = np.sort(x.reshape(2,64,2,196),axis=-1)
            mass = h.sum(-1)
            report.setdefault(name,[]).append(dict(seed=i, connected=connected(x).mean((1,2)).tolist(),
                max_hist_diff=abs(h[:,:,0]-h[:,:,1]).max(),
                mass_hit=hit(mass[:,:,0]-mass[:,:,1],y).mean()))
    for k,rows in report.items():
        print(k,np.mean([a['connected'] for a in rows],0),max(a['max_hist_diff'] for a in rows))
    save('rank_pilot.json',report)


def figure():
    from .bend_plot import plot
    x,y = dataset(64,172012)
    plot(x,ranked(x),y,172012,'Ранги','rank_tiles.png')
