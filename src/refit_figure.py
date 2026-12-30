"""Inspect a fixed global template on the first held-out arc."""
import numpy as np
import matplotlib.pyplot as plt
from . import subspace as s,refit
from .refit_report import read,dataset,out


def draw():
    doc = read('refit_AC')
    row = doc['runs'][0]
    layers,_ = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    x,y = dataset(doc['splits'])[1]['base']
    img = x[y==2][:1]
    _,(init,q,_,_,mid,_,_,_,z,_) = refit.forward(layers,p,img)
    b = init[1]
    fields = layers[1].fields(np.stack([p[2],q[0],z[0]]))[0]
    tiles = s.restrict(fields)
    scores = s.fit_score(b,tiles,True)[0]
    np.testing.assert_allclose(scores[1],mid[0])
    i = 9
    limit = np.abs(fields[:,i]).max()
    fig,axes = plt.subplots(3,6,figsize=(10,5),layout='constrained')
    for j,stage in enumerate(('Начало','Шаг 1','Шаг 2')):
        axes[j,0].imshow(img[0],cmap='gray',vmin=0,vmax=1)
        axes[j,0].set_title(stage)
        axes[j,1].set_title(f'S = {scores[j,i]:.3f}')
        for ax,v in zip(axes[j,1:],[fields[j,i].reshape(14,14),*tiles[j,:,:,i].reshape(4,7,7)]):
            ax.imshow(v,cmap='RdBu_r',vmin=-limit,vmax=limit,interpolation='nearest')
        for ax in axes[j,:2]:
            ax.axvline(6.5,color='gray',lw=.7)
            ax.axhline(6.5,color='gray',lw=.7)
        for ax in axes[j]:
            ax.axis('off')
        for ax,name in zip(axes[j,2:],['Верх слева','Верх справа','Низ слева','Низ справа']):
            ax.set_title(name,fontsize=10)
    fig.suptitle('AC · первая дуга · seed 77 · глобальная гармоника № 10 и её ограничения')
    fig.savefig(out/'refit_tiles.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    draw()
