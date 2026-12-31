"""First validation pair. Index fixed before inspecting either member."""
import matplotlib.pyplot as plt
import numpy as np
from .brightness import transform, MODES, pairs
from .rank_probe import s, read
from .run import out


def main():
    raw,_,y = pairs(175042,include_raw=True)
    x = transform(raw[0,np.argsort(y[0]*np.array([1,-1]))])
    layers,_ = s.setup(701,True,False)
    p = list(map(np.asarray,read('visible_geo_unit')['runs'][0]['weights']))
    imgs = np.stack([x[k] for k in MODES])
    q = s.forward(layers,p,imgs.reshape(-1,14,14))[1][1]
    fields = s.restrict(layers[1].fields(q)[0])[...,0].reshape(5,2,4,7,7)
    limit = abs(fields).max()
    fig,axes = plt.subplots(5,6,figsize=(10,8),layout='constrained')
    for i,row in enumerate(axes):
        for ax,a in zip(row[:2],imgs[i]):
            ax.imshow(a,cmap='gray_r',vmin=0,vmax=imgs.max(),interpolation='nearest')
            ax.axhline(6.5,color='#cc7829',lw=.7)
            ax.axvline(6.5,color='#cc7829',lw=.7)
        for ax,g in zip(row[2:],fields[i,1]):
            ax.imshow(g,cmap='RdBu_r',vmin=-limit,vmax=limit,interpolation='nearest')
        row[0].set_ylabel(['Исходные','Сглаживание','Сглаживание\nи общая сумма',
                           'Только ранги','Сглаживание\nи ранги'][i])
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax,title in zip(axes[0],['Угол','Дуга','G ↖','G ↗','G ↙','G ↘']):
        ax.set_title(title)
    fig.suptitle('Панель 175042 · первая пара · банк 701\nОграничения гармоники № 1 после адаптации к дуге · единая цветовая шкала')
    fig.savefig(out/'brightness_tiles.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    main()
