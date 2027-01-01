"""Summarize by data split, preserving the individual training seeds."""
import numpy as np
import matplotlib.pyplot as plt
from .seam import data
from .seam_run import setup,CASES,save
from .dual_run import read,out,s


def plot():
    row = read('seam_first')['geo'][0]
    m,layers,_,_ = setup(CASES[0],row['seed'])
    p = list(map(np.asarray,row['weights']))
    ds = data(179011)
    fig,axes = plt.subplots(4,5,figsize=(9,7),layout='constrained')
    x = np.concatenate([ds[k][0][4:6] for k in ['test','tangent']])
    q = m.forward(layers,p,x)[1][1]
    tiles = s.restrict(layers[1].fields(q)[0])[...,0]
    lim = abs(tiles).max()
    for i,row in enumerate(axes):
        row[0].imshow(x[i],cmap='gray_r',vmin=0,vmax=1)
        row[0].axvline(6.5,color='tab:orange',lw=.8)
        row[0].set_ylabel(['Гладко','Разрыв','Гладко','Излом'][i],rotation=0,ha='right')
        for ax,tile in zip(row[1:],tiles[i]):
            ax.imshow(tile.reshape(7,7),cmap='RdBu_r',vmin=-lim,vmax=lim)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax,k in zip(axes[0],['Вход','G ↖','G ↗','G ↙','G ↘']):
        ax.set_title(k)
    fig.suptitle('Ограничения G №1 после адаптации · seed 791 · единая шкала')
    fig.savefig(out/'seam_tiles.png',dpi=135)
    plt.close(fig)


def main():
    docs = [read('seam_'+k) for k in ('first','repeat')]
    summary = {}
    for k in docs[0]:
        if k=='base':
            continue
        rows = docs[0][k]+docs[1][k]
        r = summary[k] = dict(params=rows[0]['params'],mac=rows[0]['mac'],
                             train_cpu=sum(a['train_cpu_s'] for a in rows))
        for g in ('test','near','tangent'):
            vals = np.stack([a[g]['margins'] for a in rows])
            good = (vals>0)==np.array([1,0,0,1])
            cell = r[g] = {f:np.mean([a[g][f] for a in rows]) for f in ('acc','macro','ce','quartet','us')}
            cell.update(sd=good.mean((1,2)).std(),cm=np.sum([a[g]['cm'] for a in rows],0).tolist(),
                        straight=good[:,::2].mean(),curved=good[:,1::2].mean())
        print(k,np.round([r['test'][i] for i in ('acc','sd','straight','curved')],4))
    for name in ('probe','check'):
        d = read('seam_'+name)
        rows = d['first']+d['repeat']
        rec = summary[name] = dict(cpu=sum(a['cpu'] for a in rows))
        for k in rows[0]:
            if k in ('seed','cpu'):
                continue
            v = [a[k]['acc'] if name=='check' else [a[k][m]['acc'] for m in a[k]] for a in rows]
            rec[k] = dict(mean=np.mean(v,axis=0).tolist(),sd=np.std(v,axis=0).tolist())
            if name=='probe':
                rec[k]['keys'] = list(rows[0][k])
            else:
                print(k,np.round([np.mean(v[:3]),np.mean(v[3:]),np.mean(v),np.std(v)],4))
    save('seam_summary.json',summary)
    plot()


if __name__=='__main__':
    main()
