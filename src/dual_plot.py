"""First held-out ranked arc, repeat panel, bank 701."""
import numpy as np
import matplotlib.pyplot as plt
from .dual_run import read,out,features,s
from .dual_pairs import matched,ranked


def main():
    x,y,_ = matched(178052)
    i = int(y[0]<0)
    image = ranked(x[0,i:i+1])
    order = np.load(out/'dual_repeat.npz')['dual_order'][128:129]
    layers,_ = s.setup(701,True,False)
    p = list(map(np.asarray,read('visible_geo_unit')['runs'][0]['weights']))
    a,b,*_ = features(layers,p,image,order)
    fig,axes = plt.subplots(3,8,figsize=(12,5),layout='constrained')
    for row,key in zip(axes,['pixel','H','G']):
        def field(v):
            if key=='G':
                return s.restrict(layers[1].fields(v[key])[0])[0,:,:,0]
            if key=='H':
                return v[key][0,:,:,0]
            return v[key][0]
        data = np.concatenate([field(a),field(b)])
        lim = abs(data).max()
        for ax,tile in zip(row,data):
            ax.imshow(tile.reshape(7,7),cmap='RdBu_r',vmin=-lim,vmax=lim)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(dict(pixel='Вход',H='H №1',G='G №1')[key],rotation=0,ha='right')
    for ax,title in zip(axes[0],list('↖↗↙↘')*2):
        ax.set_title(title)
    fig.suptitle('Дуга R · 178052 · банк 701 · общая шкала внутри строки\n'
                 'Исходные окна                                      Перестановка '+str(order[0]+1))
    fig.savefig(out/'dual_tiles.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    main()
