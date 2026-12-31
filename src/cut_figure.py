"""First fresh arc, fixed seed, winner selected on three visible quadrants."""
import numpy as np
import matplotlib.pyplot as plt
from .cut_check import operators,query,prepare,model,panels,sample,sides,s
from .run import out


def main():
    layers,p = model('AD',77)
    x = next(x[:2] for label,name,x in panels(167001,128) if label==2 and name=='matched')
    b,op = operators(layers,p,x)
    q = query(layers,p,b,3)
    idx,g = prepare(layers,p,b,3)[1]
    i = idx[0]
    a,r = sides(op,g,3)
    ref = sample(layers[1],q,tile=3)[0,0,:,i]
    fig,axes = plt.subplots(1,4,figsize=(12,3.6),layout='constrained',
                         gridspec_kw={'width_ratios':[1,1,1.6,1.6]})
    for ax,v,title in zip(axes,[x[0],g[0,:,:,i]],['Первая дуга',f'Гармоника № {i+1}']):
        img = v.reshape(2,2,7,7).transpose(0,2,1,3).reshape(14,14)
        ax.imshow(img,cmap='gray' if ax is axes[0] else 'RdBu_r',interpolation='nearest')
        ax.axvline(6.5,color='gray',lw=1)
        ax.axhline(6.5,color='gray',lw=1)
        ax.plot([6.5,6.5],[6.5,13.5],lw=2,color='#efb521')
        ax.axis('off')
        ax.set_title(title)
    for j,ax in enumerate(axes[2:]):
        t = np.arange(1,8)
        ax.plot(t,a[0,0,j,0,:,i],'-o',label='PG слева',color='#2273a0')
        ax.plot(t,r[0,0,j,0,:,i],'-s',label='PG справа',color='#b63d25')
        if j:
            ax.plot(t,ref,'--',color='#555555',label='G на границе')
        ax.set_title(['Центры пикселей','Общая граница'][j])
        ax.set_xlabel('Отсчёт сверху вниз')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    lo,hi = zip(*(a.get_ylim() for a in axes[2:]))
    for ax in axes[2:]:
        ax.set_ylim(min(lo),max(hi))
    fig.suptitle('AD · seed 77 · проверка правого нижнего окна после выбора по трём остальным')
    fig.savefig(out/'cut_tiles.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    main()
