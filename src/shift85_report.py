"""Aggregate over fitted seeds. Keep panels separate."""
import numpy as np
import matplotlib.pyplot as plt
from .shift85 import load, read, out, save, setup, grid, forward, DIST, MOVES


def gallery(loader=load, tag='shift85'):
    rows,data = loader(0)
    row = rows[2]
    layer = grid(setup(16,row['seed'])[0])
    p = list(map(np.asarray,row['weights']))
    j = MOVES.index((.5,0))
    ix = [np.flatnonzero((data['t']==k)&data['mask'][j])[0] for k in range(4)]
    x = data['v'][[0,j]][:,ix]
    z,(q,_,_) = forward(layer,p,x.reshape(-1,25))
    q = q.reshape(2,4,16,6)
    fields = layer.fields(q)[0]
    dense = grid(layer,n=60).fields(q)[0]
    aligned = grid(layer,.5,n=60).fields(q[1])[0]
    fig,ax = plt.subplots(8,9,figsize=(14,12),layout='constrained')
    for i in range(8):
        k,h = divmod(i,2)
        delta = (aligned[k,h]-dense[0,k,h]).reshape(60,60)
        delta[:,54:] = np.nan
        tiles = [*x[:,k], *fields[:,k,h], *dense[:,k,h], aligned[k,h], delta,
                 dense[1,k,h]-dense[0,k,h]]
        for col,(a,tile) in enumerate(zip(ax[i],tiles)):
            n = int(np.sqrt(tile.size))
            a.imshow(tile.reshape(n,n),cmap='gray' if col<2 else 'RdBu_r',
                     vmin=0 if col<2 else -1,vmax=1,interpolation='nearest')
            a.set(xticks=[],yticks=[])
            if col==6:
                a.axvspan(53.5,59.5,color='gray')
            if col==7:
                a.set_facecolor('gray')
        ax[i,0].set_ylabel(['Line','Angle','Arc','Cross'][k]+f' H{h+1}')
    for a,name in zip(ax[0],['Input','+0.5 px','H 5x5','H shifted','H dense','H shifted','Aligned','Aligned diff','Raw diff']):
        a.set_title(name,fontsize=10)
    fig.savefig(out/f'{tag}_gallery.png',dpi=130)
    plt.close(fig)


def stats(values):
    a = np.array(values)
    return [a.mean(),a.std(ddof=1),a[:3].mean(),a[3:].mean()]


def summary():
    groups = {}
    for i in range(2):
        for r in load(i)[0]:
            groups.setdefault('original'+str(r['w']),[]).append(r['original'])
    for name in ['heads','center']:
        for r in read('shift85_'+name)['rows']:
            key = f"{name}_{r['w']}_{r['mode']}_{r['aug']}"
            groups.setdefault(key,[]).append(r['scores'])
    result = {}
    for key,rows in groups.items():
        result[key] = {}
        for k in rows[0]:
            cm = np.sum([r[k]['cm'] for r in rows],0)
            m = {f:stats([r[k][f] for r in rows]) for f in ('acc','flip','ce','macro')}
            m['paired_drop'] = stats([r[k]['lost']-r[k]['gained'] for r in rows])
            m['recall'] = (cm.diagonal()/cm.sum(1)).tolist()
            result[key][k] = m
    save('shift85_summary.json',result)
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for key in ['original4','original8','original16','center_16_mlp_0','center_16_mlp_1',
                'center_0_mlp_1','heads_0_cnn_1']:
        for a,metric in zip(axes,['acc','paired_drop']):
            a.plot(DIST,[result[key]['inside'+str(d)][metric][0] for d in DIST],'o-',label=key)
            a.set(title=metric+' (unclipped pairs)',xlabel='Shift, px')
    axes[1].legend(fontsize=7)
    fig.savefig(out/'shift85_curves.png',dpi=130)


if __name__=='__main__':
    gallery()
    summary()
