"""Rebuild panel summaries and paired foreground diagnostics."""
import numpy as np
import matplotlib.pyplot as plt
from .local84 import ARMS, images, setup, forward, save
from .local82_probe import read, out


def stats(values):
    a = np.asarray(values)
    return dict(mean=a.mean(0).tolist(), sd=a.std(0, ddof=1).tolist(),
                panels=a.reshape(2, 3, *a.shape[1:]).mean(1).tolist())


def main():
    data = [r for i in (0, 1) for r in read('local84_'+str(i))['rows']]
    probes = read('local84_probe')['rows']
    assert [(a['seed'], a['arm']) for a in data] == [(a['seed'], a['arm']) for a in probes]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5), layout='constrained')
    summary = {}
    gains = [1, .5, .25, .125]
    for arm in ARMS:
        rows, diag = [[r for r in group if r['arm'] == arm] for group in (data, probes)]
        s = summary[arm] = {}
        for k in rows[0]:
            if k.startswith(('test', 'shift', 'noise')):
                s[k] = {m:stats([r[k][m] for r in rows]) for m in rows[0][k] if m != 'cm'}
                if k in diag[0]:
                    for m in ('rho', 'median', 'scrambled_reject'):
                        s[k][m] = stats([r[k][m] for r in diag])
        s['rmse'] = {k:stats([r['rmse'][k] for r in diag]) for k in diag[0]['rmse']}
        s['cpu_train_eval_s'] = sum(r['train_cpu_s']+r['eval_cpu_s'] for r in rows)
        s['cpu_probe_s'] = sum(r['sensitivity_cpu']+r['geometry']['cpu'] for r in diag)
        for ax, (name, metric) in zip(axes[0], [('test','acc'), ('shift','acc'),
                                                ('test','reject'), ('noise','reject')]):
            xs = [0, .02, .1] if name == 'noise' else gains
            ax.plot(xs, [s[name+str(g)][metric]['mean'] for g in xs], 'o-', label=arm)
            ax.set(title=name+' '+metric, ylim=(-.03, 1.04),
                   xlabel='Noise ceiling' if name == 'noise' else 'Contrast')
    axes[0, 0].legend(fontsize=8)
    r = next(r for r in data if r['arm'] == 'contrast')
    layer, _ = setup(32, r['seed'])
    x = images(r['base'])['test'][0][0]
    u = np.array([0*x, .25*x, x])
    q = forward(layer, list(map(np.asarray, r['weights'])), u)[1][0]
    h = layer.fields(q)[0]
    for ax, title, tiles in zip(axes[1], ['Input', 'H1', 'H2', 'H3'], [u, *h.transpose(1,0,2)[:3]]):
        ax.imshow(np.hstack(tiles.reshape(3,7,7)), cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_title(title+' (0 / 0.25 / 1)', fontsize=10)
        ax.axis('off')
    fig.savefig(out/'local84.png', dpi=150)
    save('local84_summary.json', summary)


if __name__ == '__main__':
    main()
