"""First natural examples with the lower right quadrant hidden."""
import numpy as np
import matplotlib.pyplot as plt
from .transfer_run import model,panels
from .transfer import bank,adapt,s
from .run import out


def draw():
    layers,p = model('AD',77)
    fig,axes = plt.subplots(2,5,figsize=(10,4.5),layout='constrained')
    for ax,(_,_,x) in zip(axes,(t for t in panels(164001) if t[1]=='natural')):
        b = bank(layers,p,x[:1])
        _,score,g = adapt(layers,p,b[:,:3],np.arange(3))
        i = score[0].argmax()
        field = g[0,:,:,i]
        target = field[3]
        projected = s.project(b[0,3],target[:,None])[0][:,0]
        def join(t):
            return t.reshape(2,2,7,7).transpose(0,2,1,3).reshape(14,14)
        visible = join(x[0]).copy()
        visible[7:,7:] = np.nan
        lim = abs(field).max()
        for j,img in enumerate([visible,join(field),target,x[0,3],projected]):
            style = dict(cmap='gray',vmin=0,vmax=1) if j in (0,3) else dict(cmap='RdBu_r',vmin=-lim,vmax=lim)
            ax[j].imshow(img.reshape(14 if j<2 else 7,-1),interpolation='nearest',**style)
            if j<2:
                ax[j].axvline(6.5,color='gray',lw=.7)
                ax[j].axhline(6.5,color='gray',lw=.7)
            ax[j].axis('off')
        for a,t in zip(ax,['Видимые окна',f'Выбор G № {i+1}','Ограничение G','Скрытый вход','Проекция на B']):
            a.set_title(t,fontsize=10)
    fig.suptitle('Перенос на правое нижнее окно · AD · seed 77')
    fig.savefig(out/'transfer_tiles.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    draw()
