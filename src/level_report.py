"""Paired contrasts conditional on the two splits, and a fixed visual example."""
import numpy as np
import matplotlib.pyplot as plt
from .level_probe import panel,setup,CASES,read,save
from .run import out

LABEL = np.array([1,0,0,1])


def contrast(a,b):
    # Split-specific resampling, shared quartet index for the three models.
    rng = np.random.default_rng(180)
    d = ((a>0)==LABEL).mean(-1)-((b>0)==LABEL).mean(-1)
    samples = []
    for v in d.reshape(2,3,100):
        w = rng.integers(50,size=(3000,2,50))*2+np.arange(2)[None,:,None]
        by_seed = v[:,w].mean((2,3)).T
        samples.append(np.take_along_axis(by_seed,rng.integers(3,size=(3000,3)),1).mean(1))
    return dict(delta=d.mean(),splits=d.reshape(2,3,-1).mean((1,2)).tolist(),
                ci=np.quantile(np.mean(samples,0),[.025,.975]).tolist())


def plot():
    row = read('level_first')['geo'][0]
    m,layers,_,_ = setup(CASES[0],row['seed'])
    p = list(map(np.asarray,row['weights']))
    x = np.concatenate([panel(180091,2,'mix',flag)[0][[1,5]] for flag in (False,True)])
    q = m.forward(layers,p,x)[1][1]
    tiles = m.restrict(layers[1].fields(q)[0])[...,0]
    lim = abs(tiles).max()
    fig,axes = plt.subplots(4,5,figsize=(9,7),layout='constrained')
    for row,i,label in zip(axes,[0,2,1,3],['Разрыв','Перестановка','Излом','Перестановка']):
        row[0].imshow(x[i],cmap='gray_r',vmin=0,vmax=1)
        row[0].axvline(6.5,color='orange',lw=.9)
        row[0].set_ylabel(label,rotation=0,ha='right')
        for ax,tile in zip(row[1:],tiles[i]):
            ax.imshow(tile.reshape(7,7),cmap='RdBu_r',vmin=-lim,vmax=lim)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax,title in zip(axes[0],['Вход','G ↖','G ↗','G ↙','G ↘']):
        ax.set_title(title)
    fig.suptitle('Панель 180091 · seed 801 · ограничения G №1 в общей шкале')
    fig.savefig(out/'level_tiles.png',dpi=135)
    plt.close(fig)


def main():
    runs = [read('level_'+k) for k in ('first','repeat')]
    doc = {}
    margins = {}
    for key in list(runs[0])[1:]:
        rows = runs[0][key]+runs[1][key]
        item = doc[key] = dict(params=rows[0]['params'],mac=rows[0]['mac'],
                               cpu=sum(a['train_cpu_s'] for a in rows))
        for group in ('gap','mix','bend'):
            r = [a[group] for a in rows]
            item[group] = {k:np.mean([v[k] for v in r]) for k in ('ce','acc','macro','us','quartet')}
            item[group].update(sd=np.std([v['acc'] for v in r]),cm=np.sum([v['cm'] for v in r],0).tolist())
        margins[key] = np.array([a['mix']['margins'] for a in rows])
        print(key,np.round([item[g]['acc'] for g in ('gap','mix','bend')]+
                           [item['mix'][k] for k in ('sd','ce','us','quartet')],5))
    doc['geo_sum'] = contrast(margins['geo'],margins['sum'])
    d = read('level_probe')
    rows = d['first']['geo']+d['repeat']['geo']
    for k in ('score','head','step','blank','perm'):
        doc[k+'_drop'] = contrast(*[np.array([r[k][t]['margins'] for r in rows]) for t in ('clean','moved')])
    z = np.load(out/'level_transfer.npz')
    def both(k):
        return np.concatenate([z[t+'_'+k] for t in ('first','repeat')])
    doc['recalibration'] = contrast(both('ce_res_step_moved_moved'),both('ce_res_step_clean_moved'))
    doc['training'] = contrast(both('ce_res_step_moved_moved'),both('init_res_step_moved_moved'))
    for k,v in doc.items():
        if 'ci' in v:
            print(k,np.round([v['delta'],*v['ci']],4))
    save('level_summary.json',doc)
    plot()


if __name__=='__main__':
    main()
