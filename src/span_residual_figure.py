"""Fixed example from the held-out panel, with common color scale."""
import matplotlib.pyplot as plt
import numpy as np
from .residual_run import local,query,maps,model,panels,out
from .span_residual import planted


def main():
    layers,p = model('AD',77)
    x = next(x[:1] for label,name,x in panels(168003,64) if label==2 and name=='matched')
    b,e = local(layers,p,x)
    g,t,w = query(layers,p,b,3)
    i = w[0]
    a,f,v,z = planted(layers,p,.6)
    examples = [(a[i,3],f[i,3],v[i,3],z[i,3]),
                (b[0,3],e[0,3],g[0,3,:,i,None],t[0,3,:,i,None])]
    fig,axes = plt.subplots(2,4,figsize=(10,5),layout='constrained',
                            gridspec_kw={'width_ratios':[1,1,1,2]})
    for row,(basis,edge,field,cut) in zip(axes,examples):
        coeff = [op@field for op in maps(basis)[0]]
        limit = np.max(np.abs(field))
        for ax,img,key in zip(row,[field,*[basis@c for c in coeff]],['G','SVD','Ridge']):
            ax.imshow(img.reshape(7,7),vmin=-limit,vmax=limit,cmap='RdBu_r',interpolation='nearest')
            ax.set_title(key)
            ax.set_xticks([])
            ax.set_yticks([])
        for y,name,style in zip([cut,*[edge@c for c in coeff]],['G','SVD','Ridge'],['k-','o--','x:']):
            row[3].plot(np.arange(1,8),y[:7,0],style,label=name)
        row[3].set_title('Левая граница')
        row[3].legend(fontsize=8)
    axes[0,0].set_ylabel('Фазовая пара')
    axes[1,0].set_ylabel('Локальный банк')
    fig.suptitle(f'AD · seed 77 · гармоника № {i+1} · правое нижнее окно\nВерх — исходная G, низ — G после адаптации по трём окнам')
    fig.savefig(out/'residual_tiles.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    main()
