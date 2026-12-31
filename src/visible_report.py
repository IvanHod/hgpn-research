"""CE gradient check, summary and fixed example of restrictions."""
import numpy as np
import matplotlib.pyplot as plt
from .visible_pairs import read, panel, s, bank, adapt, normalize, basis
from .run import save, out, sample, render


def check(layers, p):
    rows = sample(3, 170004)
    x, y = render(rows, 14), rows[:, 0].astype(int)
    rng = np.random.default_rng(70)
    _, grad = s.backward(layers, p, x, y)
    checks = []
    for i in range(4):
        v = rng.normal(size=p[i].shape)
        v /= np.linalg.norm(v)
        def loss(step):
            q = p.copy()
            q[i] = p[i]+step*v
            z = s.forward(layers, q, x)[0]
            return (np.logaddexp.reduce(z, axis=1)-z[np.arange(len(y)),y]).mean()
        estimate = (loss(1e-6)-loss(-1e-6))/2e-6
        exact = (grad[i]*v).sum()
        np.testing.assert_allclose(estimate, exact, atol=1e-7, rtol=1e-5)
        checks.append(dict(block=i, norm=np.linalg.norm(grad[i]), absolute=abs(estimate-exact)))
    return checks


def figure(layers, initial, trained):
    x = normalize(panel(170011, 0)[1][:2], False)
    fig, axes = plt.subplots(2, 6, figsize=(11, 4), layout='constrained')
    for row, p, name in zip(axes, (initial, trained), ('До CE', 'После CE')):
        b = bank(layers, p, x)
        _, score, g = adapt(layers, p, b[:, :3], np.arange(3))
        i = score[0].argmax()
        f = g[0, :, :, i]
        u = basis(b[:, 3])
        projected = (u@u.swapaxes(1, 2))@f[3]
        fields = [*f, *projected]
        limit = np.abs(fields).max()
        for ax, a, title in zip(row, fields, ['G ↖','G ↗','G ↙','G ↘','Своя цель','Чужая цель']):
            ax.imshow(a.reshape(7,7), cmap='RdBu_r', vmin=-limit, vmax=limit)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f'{name}\n№ {i+1}')
        for ax, a in zip(row[-2:], projected):
            ax.set_xlabel(f'Доля энергии {a@a/(f[3]@f[3]):.3f}')
    fig.suptitle('Прямая · панель 170011 · seed 701 · первое изображение\n'
                 'Выбор по трём окнам и проекции в правом нижнем окне · шкала общая внутри строки')
    fig.savefig(out/'visible_tiles.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    runs = read('visible_geo_unit')['runs']
    report = {}
    for r in runs:
        layers, initial = s.setup(r['seed'], True, False)
        p = list(map(np.asarray, r['weights']))
        report[str(r['seed'])] = check(layers, p)
        if r['seed'] == 701:
            figure(layers, initial, p)
    save('visible_grad.json', report)
    for key in ['geo_unit','single8','single16','mean','ordered','dualchange']:
        rows = read('visible_'+key)['runs']
        a = np.array([r['full']['acc'] for r in rows])
        cm = np.sum([r['full']['cm'] for r in rows], axis=0)
        print(key, rows[0]['params'], rows[0]['mac'], a.mean(), a.std(ddof=1),
              *[np.mean([r[k] for r in rows]) for k in ['ce','train_cpu_s','us']], cm.tolist())
