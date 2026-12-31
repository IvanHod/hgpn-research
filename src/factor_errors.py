"""Audit paired mistakes. The illustration intentionally selects a hard test pair."""
import numpy as np
import matplotlib.pyplot as plt
from .factor_report import bootstrap, correct
from .pair_factor import read, pairs, out, s
from .run import save


def audit(z):
    stats = bootstrap()
    raw,rank = [correct(z[k+'_original'][:,0,0]) for k in ('raw','rank')]
    pixel = correct(z['rank_pixel'][0,0])
    error = (1-rank)*pixel
    both = rank*pixel
    d = dict(raw_rescue=stats(raw*error), persistent=stats((1-raw)*error),
             lost=stats(raw*(1-rank)), gained=stats((1-raw)*rank))
    for k in ('raw_radius','rank_radius','raw_mass'):
        # Direction learned on calibration panel, never inferred from the test set.
        delta = z[k][0]
        scalar = correct(delta[1:]*np.sign(delta[0].mean()))
        d[k] = dict(all=stats(scalar),on_error=(error*scalar).sum()/error.sum(),
                    on_success=(both*scalar).sum()/both.sum())
    return d


def example(z):
    wrong = (z['rank_original'][:,0,0] < 0).sum(0)
    mask = (wrong==6)&(z['rank_pixel'][0,0]>0)
    panel, pair = np.argwhere(mask)[0]
    seed = int(z['ids'][panel+1])
    raw,rank,y = pairs(seed,include_raw=True)
    order = np.argsort(y[pair]*np.array([1,-1]))
    layers,_ = s.setup(701,True,False)
    p = list(map(np.asarray,read('visible_geo_unit')['runs'][0]['weights']))
    fig,axes = plt.subplots(4,5,figsize=(9,7),layout='constrained')
    imgs = np.concatenate([a[pair,order] for a in (raw,rank)])
    cache = s.forward(layers,p,imgs)[1]
    i = cache[8].mean(0).argmax()
    fields = s.restrict(layers[1].fields(cache[1])[0])[...,i]
    lim = abs(fields).max()
    for j,row in enumerate(axes):
        row[0].imshow(imgs[j],vmin=0,vmax=1,cmap='gray_r')
        row[0].set_ylabel(['Исходное','Ранги'][j//2]+' · '+['угол','дуга'][j%2])
        for ax,v in zip(row[1:],fields[j]):
            ax.imshow(v.reshape(7,7),vmin=-lim,vmax=lim,cmap='RdBu_r')
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax,title in zip(axes[0],['Вход','↖','↗','↙','↘']):
        ax.set_title(title)
    fig.suptitle(f'Панель {seed} · пара {pair+1} · банк 701 · ограничения G № {i+1}\n'
                 'После ранговой обработки ошиблись все шесть банков, пиксельный метод ответил верно')
    fig.savefig(out/'factor_error.png',dpi=140)
    plt.close(fig)
    return dict(panel=seed,pair_one_based=int(pair+1),harmonic_one_based=int(i+1),
                raw_hits=int((z['raw_original'][:,0,0,panel,pair]>0).sum()))


if __name__=='__main__':
    doc = {}
    for stage in ('first','repeat','reverse'):
        with np.load(out/f'factor_{stage}.npz') as z:
            doc[stage] = audit(z)
            if stage=='repeat':
                doc['example'] = example(z)
    save('factor_errors.json',doc)
