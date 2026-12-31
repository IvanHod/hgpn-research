"""First arc on the first fresh panel. Show restrictions for the true target."""
import numpy as np
import matplotlib.pyplot as plt
from .context_gain import model, panels, local, maps, query, scores, calibrate, split, render, sample
from .refit_report import out


def main():
    layers, p = model('AD', 77)
    prior = calibrate(layers, p, split(render(sample(128, 169000), 14)))
    x = next(x[:2] for label, name, x in panels(169003, 128) if label == 2 and name == 'matched')
    b = local(layers, p, x)[0]
    g = query(layers, p, b, 3)[0]
    proj = b[:, 3] @ maps(b[:, 3])[0][0]
    raw, gain = scores(g[:, 3], proj, prior[3])
    fig, axes = plt.subplots(2, 6, figsize=(11, 4), layout='constrained')
    for row, values, name in zip(axes, (raw, gain), ('Проекция', 'С поправкой')):
        i = values[0, 0].argmax()
        fields = g[0, :, :, i]
        imgs = [*fields, *(proj @ fields[3])]
        limit = np.max(np.abs(imgs))
        for ax, img, title in zip(row, imgs, ['G ↖', 'G ↗', 'G ↙', 'G ↘', 'Верная цель', 'Чужая цель']):
            ax.imshow(img.reshape(7, 7), cmap='RdBu_r', vmin=-limit, vmax=limit)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f'{name}\n№ {i+1}')
        for j in range(2):
            row[4+j].set_xlabel(f'Оценка {values[0,j,i]:.3f}')
    fig.suptitle('AD · seed 77 · дуга 169003 · выбор по верной цели для иллюстрации\n'
                 'Четыре ограничения G и две проекции её нижней правой части · шкала общая внутри строки')
    fig.savefig(out/'context_tiles.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()
