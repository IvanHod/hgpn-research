"""Cycle 83. Pool equally sized panels and show a fixed perturbation."""
import numpy as np
import matplotlib.pyplot as plt
from .local83 import read,out,save,setup
from .local83_stress import data,response


def report():
    docs = sum((read(f'local83_{i}')['rows'] for i in (0,1)),[])
    stress = read('local83_stress')['rows']
    metric = read('local83_metric')['rows']
    q = np.load(out/'local83_metric.npz')['errors']
    series = [dict(np.load(out/f'local83_{i}.npz')) for i in (0,1)]
    values = {k:np.concatenate([z[k] for z in series]) for k in series[0]}
    summary = dict(seam=['clean','transfer','refit'],curve=['clean','shift'],heads=['linear','quadratic'],
                   cpu=[sum(r['cpu'] for r in group) for group in (docs,stress,metric)])
    for w in (4,8,16,24,32):
        idx = [i for i,r in enumerate(docs) if r['width']==w]
        row = summary[str(w)] = {}
        for k,a in values.items():
            mse = (a[idx]**2).mean(3)
            row[k] = dict(rmse=np.sqrt(mse.mean(0)).tolist(),sd=np.sqrt(mse).std(0).tolist(),
                          by_panel=np.sqrt(mse.reshape(2,3,*mse.shape[1:]).mean(1)).tolist())
        for k in ('shape','no_phase','raw','fields'):
            rank = np.array([docs[i][k]['rank'] for i in idx])
            row[k+'_min_rank'] = int(rank.min())
        if w>=16:
            ids = [i for i,r in enumerate(metric) if r['width']==w]
            row['metric_rmse'] = np.sqrt((q[ids]**2).mean((0,2))).tolist()
        if w in (16,32):
            r = [a for a in stress if a['width']==w]
            for k in ('shift','noise','background'):
                row[k] = {m:np.mean([a[k][m] for a in r]) for m in
                          ('phase_rms','amp_rms','field_rms','phase_over_pi','flip','confidence')}
            for k in r[0]['probes']:
                acc = np.array([[[v['acc'] for v in t] for t in b['probes'][k]] for b in r])
                row['new_'+k] = dict(mean=acc.mean(0).tolist(),sd=acc.std(0).tolist())
        print(w,np.round([row['seam_'+k]['rmse'][2][j][3] for k in
                          ['pixel','random','raw','physical','fields','span','ridge'] for j in (0,1)],4))
    save('local83_summary.json',summary)
    return summary


def plot(doc):
    fig = plt.figure(figsize=(11,7),layout='constrained')
    grid = fig.add_gridspec(3,6,height_ratios=[2.2,1,1])
    widths = [4,8,16,24,32]
    for i,title in enumerate(['Линейное считывание','Квадратичное считывание']):
        ax = fig.add_subplot(grid[0,i*3:i*3+3])
        for k,label in [('pixel','Пиксели'),('raw','q'),('physical','Физ. параметры'),
                        ('fields','Поля H'),('span','SVD')]:
            ax.plot(widths,[doc[str(w)]['seam_'+k]['rmse'][2][i][3] for w in widths],'-o',label=label)
        ax.set(title=title,xticks=widths,ylim=(0,.62),xlabel='Число гармоник',ylabel='RMSE наклона')
        ax.grid(alpha=.2)
        if i==0:
            ax.legend(ncol=2,fontsize=8)
    row = next(r for r in read('local82_wide')['rows'] if r['width']==32)
    layer,_ = setup(32,row['seed'])
    x = np.stack([v[0] for v in data(183011)[5:7]])
    h = response(layer,list(map(np.asarray,row['weights'])),x)[2][:,:5]
    lim = abs(h).max()
    for i in range(2):
        for j in range(6):
            ax = fig.add_subplot(grid[1+i,j])
            if j:
                ax.imshow(h[i,j-1].reshape(7,7),cmap='RdBu_r',vmin=-lim,vmax=lim)
            else:
                ax.imshow(x[i].reshape(7,7),cmap='gray_r',vmin=0,vmax=1)
                ax.set_ylabel(['Исходное','Сдвиг +0.5'][i])
            if not i:
                ax.set_title('Вход' if j==0 else f'H №{j}')
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle('Стык с переставленными сечениями · ниже реакция на сдвиг, seed 821, панель 183017')
    fig.savefig(out/'local83.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    plot(report())
