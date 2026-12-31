"""Illustrate local restrictions of the same global harmonic on a matched pair."""
import numpy as np
import matplotlib.pyplot as plt
from .bend_run import dataset, fixed_area, IDS, read, s
from .run import out


def main():
    raw,y = map(np.stack,zip(*(dataset(64,i) for i in IDS)))
    mask = fixed_area(raw,171020)
    plot(raw[1],mask[1],y[1],171012,'16 точек','bend_tiles.png')


def plot(raw,mask,y,panel,mode,filename):
    layers, _ = s.setup(701,True,False)
    p = list(map(np.asarray,read('visible_geo_unit')['runs'][0]['weights']))
    order = np.argsort(y[0]*np.array([1,-1]))
    fig, axes = plt.subplots(4,6,figsize=(10,7),layout='constrained')
    for pos in range(2):
        x = mask[pos,0,order]
        cache = s.forward(layers,p,x)[1]
        i = cache[8].mean(0).argmax()
        g = s.restrict(layers[1].fields(cache[1])[0])[...,i]
        limit = np.max(abs(g))
        for j in range(2):
            row = axes[2*pos+j]
            for ax, v in zip(row[:2], [raw[pos,0,order[j]], x[j]]):
                ax.imshow(v,cmap='gray_r',vmin=0,vmax=1)
                ax.axvline(6.5,color='#e78039',lw=.8)
                ax.axhline(6.5,color='#e78039',lw=.8)
            for ax, field in zip(row[2:],g[j]):
                ax.imshow(field.reshape(7,7),vmin=-limit,vmax=limit,cmap='RdBu_r')
            for ax in row:
                ax.set_xticks([])
                ax.set_yticks([])
            row[0].set_ylabel(['Внутри','Граница'][pos]+' · '+['угол','дуга'][j])
        for ax,title in zip(axes[2*pos],['Исходное',mode,f'G №{i+1} ↖','↗','↙','↘']):
            ax.set_title(title)
    fig.suptitle(f'Первая пара {panel} · seed 701 · ограничения G после адаптации\n'
                 'Для иллюстрации выбран общий индекс по среднему начальному score пары')
    fig.savefig(out/filename,dpi=140)
    plt.close(fig)


if __name__=='__main__':
    main()
