"""Plot the same learned global template in each arrangement and paired intervals."""
import matplotlib.pyplot as plt
import numpy as np
from .axis_probe import layouts, s
from .rank_probe import read
from .run import out


def main():
    row = read('visible_geo_unit')['runs'][0]
    layer = s.setup(row['seed'],True,False)[0][1]
    q = np.asarray(row['weights'][2])
    fields = {k:f[...,0].reshape(2,2,7,7).transpose(0,2,1,3).reshape(14,14)
              for k,f,_ in layouts(layer,q)}
    limit = abs(fields['original']).max()
    fig = plt.figure(figsize=(10,8),layout='constrained')
    grid = fig.add_gridspec(3,4,height_ratios=[1,1,1.25])
    for row,axis in enumerate('xy'):
        for col,(suffix,title) in enumerate(zip(['original','swap','local','mirror'],
                ['Исходная G','Обмен окон','Отражение в окнах','Целое отражение'])):
            ax = fig.add_subplot(grid[row,col])
            key = 'original' if not col else axis+'_'+suffix
            ax.imshow(fields[key],vmin=-limit,vmax=limit,cmap='RdBu_r',interpolation='nearest')
            ax.axhline(6.5,c='black',lw=.7)
            ax.axvline(6.5,c='black',lw=.7)
            ax.set_xticks([])
            ax.set_yticks([])
            if not row:
                ax.set_title(title)
            if not col:
                ax.set_ylabel('По горизонтали' if not row else 'По вертикали')
    ax = fig.add_subplot(grid[2,:])
    ax.axvline(0,color='gray',lw=1)
    for i,stage in enumerate(['first','repeat']):
        doc = read('axis_'+stage)
        for j,group in enumerate(['radius','ordinary']):
            for y,k in enumerate(['trained','initial','sum']):
                r = doc[group]['metrics'][k+'_C']
                m,lo,hi = 100*np.array([r['mean'],*r['ci']])
                ax.errorbar(m,2*i+j+(y-1)*.21,xerr=[[m-lo],[hi-m]],fmt='o',capsize=3,
                            color=['#056a73','#ba5723','#67589e'][y],
                            label=['Обученные G','Исходные G','Арифметическое'][y] if i+j==0 else None)
    ax.set_yticks(range(4),['I · близкий радиус','I · обычные','II · близкий радиус','II · обычные'])
    ax.invert_yaxis()
    ax.set_xlabel('Целостные минус частичные раскладки, среднее двух осей, п.п. · 95% интервалы')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3,frameon=False)
    fig.suptitle('Четыре ограничения одной гармоники до адаптации · seed 701 · № 1')
    fig.savefig(out/'axis_layout.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    main()
