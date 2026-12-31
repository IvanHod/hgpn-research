"""First arc on the first held-out repeat panel. Fixed template indices."""
import numpy as np
import matplotlib.pyplot as plt
from .step_run import read, out, s, first, cross, downstream
from .brightness import transform
from .rank_radius import pairs


def main():
    x,_,y = pairs(176052,include_raw=True)
    modes = transform(x[0,[int(y[0]<0)]])
    layers,_ = s.setup(701,True,False)
    p = list(map(np.asarray,read('visible_geo_unit')['runs'][0]['weights']))
    steps,_ = cross(*(first(layers[0],p,modes[k])['delta'] for k in ('mass','joint')))
    imgs = []
    for delta in steps.values():
        h,z = downstream(layers,p,delta)
        g = s.restrict(layers[1].fields(z)[0])
        imgs.append(np.concatenate([h[0,:,0],g[0,:,:,0]]).reshape(8,7,7))
    limits = np.repeat(np.abs(imgs).reshape(4,2,-1).max((0,2)),4)
    fig,axes = plt.subplots(4,8,figsize=(12,6.5),layout='constrained')
    for row,fields,name in zip(axes,imgs,['M · сумма','L · длина R','D · направление R','R · ранги']):
        for ax,img,lim in zip(row,fields,limits):
            ax.imshow(img,cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(name,rotation=0,ha='right',va='center')
    for j,ax in enumerate(axes[0]):
        ax.set_title(('H' if j<4 else 'G')+' '+'↖↗↙↘'[j%4])
    fig.suptitle('Дуга · панель 176052 · первая пара · банк 701\n'
                 'Поля H № 1 и ограничения G № 1 после адаптации · своя шкала для каждого слоя')
    fig.savefig(out/'step_tiles.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    main()
