"""Fixed example, equal color scales within rows."""
import numpy as np
import matplotlib.pyplot as plt
from .edge_queries import fit,predict,queries,model,training,panels
from .edge_probe import s,fields,BORDER
from .run import out


def draw():
    layers,p = model('AD',77)
    weights = fit(layers,p,training())
    x = next(x[:1] for label,name,x in panels(165003,128) if label==2 and name=='matched')
    f = dict(queries(layers,p,x))
    g = s.restrict(layers[1].fields(p[2])[0])[...,9]
    b = fields(layers,p,x)[1]
    pg = s.project(b,g[...,None])[0][...,0]
    def whole(v):
        return v.reshape(2,2,7,7).transpose(0,2,1,3).reshape(14,14)
    def boundary(v):
        y = np.full((4,49),np.nan)
        y[:,BORDER] = v
        return whole(y)
    rows = [(whole(x),'Первая дуга'),(boundary(x[0,:,BORDER].T),'Истинные края'),
            (boundary(predict(weights,'scores',f['scores'])[0]),'Из 32 оценок'),
            (boundary(predict(weights,'traces',f['traces'])[0]),'Из 32 проекций')]
    fig,axes = plt.subplots(2,4,figsize=(9,4.9),layout='constrained')
    for ax,(img,label) in zip(axes[0],rows):
        ax.imshow(img,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        ax.set_title(label,fontsize=10)
    lim = np.abs(g).max()
    for j,ax in enumerate(axes[1]):
        ax.imshow(np.hstack([g[j].reshape(7,7),np.full((7,1),np.nan),pg[j].reshape(7,7)]),
                  cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
        ax.set_title(f'Окно {j+1} · G и PG',fontsize=10)
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle('AD · seed 77 · панель 165003 · ограничения гармоники № 10')
    fig.savefig(out/'edge_tiles.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    draw()
