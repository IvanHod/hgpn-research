"""A fixed blind query and the shared-mass confound."""
import matplotlib.pyplot as plt
import numpy as np
from .trace_mass import normalize,panels
from .transfer_run import model
from .trace_match import bank,prepare,s


def join(x):
    return x.reshape(2,2,7,7).transpose(0,2,1,3).reshape(14,14)


def main():
    x = next(x[:2] for label,name,x in panels(166005,128) if label==2 and name=='matched')
    layers,p = model('AD',77)
    b = bank(layers,p,x)
    idx,g = prepare(layers,p,b,3)[1]
    g = g[np.arange(2),:,:,idx]
    pg = s.project(b,g[...,None])[0][...,0]
    fig,axes = plt.subplots(2,5,figsize=(11,4.6),layout='constrained')
    for i,row in enumerate(axes):
        img = join(x[i]).copy()
        img[7:,7:] = np.nan
        row[0].imshow(img,cmap='gray',vmin=0,vmax=1)
        row[0].set_title('Три окна')
        lim = np.abs(g[i]).max()
        for ax,field,title in zip(row[1:3],[g[i],pg[i]],[f'G № {idx[i]+1}','PG с верной целью']):
            ax.imshow(join(field),cmap='RdBu_r',vmin=-lim,vmax=lim)
            ax.set_title(title)
        for ax in row[:3]:
            ax.axis('off')
            ax.axvline(6.5,c='gray',lw=.7)
            ax.axhline(6.5,c='gray',lw=.7)
        for ax,shared in zip(row[3:],[True,False]):
            mass = normalize(x,shared)[i].sum(-1)
            ax.bar(range(1,5),mass,color=['#30688e']*3+['#e47248'])
            ax.set_xticks(range(1,5))
            ax.set_ylim(0,1.2*max(1,x.sum(-1).min(1).max()))
            ax.set_title(('Общая' if shared else 'Фиксированная')+f' · {mass[3]:.2f}',fontsize=10)
    fig.suptitle('Первая пара дуг · AD, seed 77 · сумма яркости по окнам, цель выделена оранжевым')
    fig.savefig('results/trace_tiles.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    main()
