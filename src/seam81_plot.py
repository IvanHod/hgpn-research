"""Fixed example and diagnostic calibration curves."""
import matplotlib.pyplot as plt
import numpy as np
from .edge_decode_run import read,s,panel,out


def main():
    doc = read('seam81_summary')
    fig = plt.figure(figsize=(11,8),layout='constrained')
    grid = fig.add_gridspec(3,10,height_ratios=[2.3,1,1])
    for j,name in enumerate(('Положение на стыке, пиксели','Наклон, пиксели / пиксель')):
        ax = fig.add_subplot(grid[0,5*j:5*j+5])
        for k,label in [('edge','Два сечения'),('H','Поля H'),('ridge','Ridge'),
                        ('step','Шаг G'),('G','Ограничения G')]:
            ax.plot(doc['sizes'],np.array(doc['scale'][k]['rmse'])[:,2+j],'-o',label=label)
        ax.set_xscale('log',base=2)
        ax.set_xticks(doc['sizes'],labels=doc['sizes'])
        ax.set_xlabel('Семейств для калибровки')
        ax.set_ylabel('RMSE')
        ax.set_ylim(0,1)
        ax.set_title(name)
        ax.grid(alpha=.2)
        if not j:
            ax.legend(fontsize=8,ncol=2)
    row = read('level_first')['geo'][0]
    layers,_ = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    x = np.stack([panel(181092,2,'mix',flag)[0][5] for flag in (False,True)])
    z = s.forward(layers,p,x)[1][1]
    g = s.restrict(layers[1].fields(z)[0])[...,0]
    lim = abs(g).max()
    for i,label in enumerate(['Исходный','Перестановка']):
        for k in range(5):
            ax = fig.add_subplot(grid[1+i,2*k:2*k+2])
            if k==0:
                ax.imshow(x[i],cmap='gray_r',vmin=0,vmax=1)
                ax.axvline(6.5,color='orange',lw=.9)
                ax.set_ylabel(label)
            else:
                ax.imshow(g[i,k-1].reshape(7,7),cmap='RdBu_r',vmin=-lim,vmax=lim)
            if not i:
                ax.set_title(['Вход','G ↖','G ↗','G ↙','G ↘'][k])
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle('Калибровка на переставленных сечениях · ниже G №1, seed 801, панель 181092')
    fig.savefig(out/'seam81.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    main()
