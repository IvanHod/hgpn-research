"""Fixed local fields, blank response and width curves."""
import numpy as np
import matplotlib.pyplot as plt
from .local82_probe import read,out,setup,forward,seams


def main():
    rows = read('local82_summary')['rows']
    banks = [rows['ring_center_'+str(i)] for i in (4,8,16,24,32)]
    fig = plt.figure(figsize=(12,8),layout='constrained')
    grid = fig.add_gridspec(4,14,height_ratios=[2.3,1,1,1])
    widths = [4,8,16,24,32]
    for i,title in enumerate(['Локальная точность, %','Наклон после перекалибровки, RMSE']):
        ax = fig.add_subplot(grid[0,7*i:7*i+7])
        if i==0:
            for k,label in [('test','Исходные'),('shift','Сдвиг на 0.5 пикселя')]:
                ax.errorbar(widths,[100*r[k]['acc'] for r in banks],
                            yerr=[100*r[k]['sd'] for r in banks],label=label,marker='o')
        else:
            for k,label in [('pixel','Пиксели'),('raw','Параметры'),('fields','Поля H'),
                            ('span','SVD'),('ridge','Ridge')]:
                ax.plot(widths,[r['seam_'+k]['rmse'][2][3] for r in banks],'-o',label=label)
        ax.set_xticks(widths)
        ax.set_xlabel('Гармоник в окне')
        ax.set_title(title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8,ncol=2)
    row = next(r for r in read('local82_wide')['rows'] if r['width']==32)
    layer,_ = setup(32,row['seed'])
    p = list(map(np.asarray,row['weights']))
    x = np.stack([np.zeros(49)]+[seams(182122,m)[0][0] for m in (False,True)])
    q = forward(layer,p,x)[1][0]
    h = layer.fields(q)[0][:,:6]
    lim = abs(h).max()
    for i,name in enumerate(['Фон','Штрих','Перестановка']):
        for j in range(7):
            ax = fig.add_subplot(grid[i+1,2*j:2*j+2])
            if j:
                ax.imshow(h[i,j-1].reshape(7,7),cmap='RdBu_r',vmin=-lim,vmax=lim)
            else:
                ax.imshow(x[i].reshape(7,7),cmap='gray_r',vmin=0,vmax=1)
                ax.set_ylabel(name)
            if i==0:
                ax.set_title('Вход' if not j else f'H №{j}')
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle('Первый слой ring+ · внизу первые 6 из 32 полей, seed 821 · общая шкала H')
    fig.savefig(out/'local82.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    main()
