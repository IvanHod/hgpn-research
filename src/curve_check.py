"""Independent numerical checks and one fixed arc illustration."""
import numpy as np
import matplotlib.pyplot as plt
from .step_run import panels,read,s,first,downstream,out
from .curvature import terms
from .run import save


def norm(a):
    return float(np.linalg.norm(a))


def check(layer,q,d):
    f,l,c = terms(layer,q,d)
    alt = terms(layer,q,d,eps=1e-5)[2]
    result = dict(eps_relative=norm(alt-c)/norm(c))
    for t in (1/64,1/16,1):
        h = layer.fields(q+t*d)[0]-f
        result[str(t)] = [norm(h-t*l)/norm(h),norm(h-t*l-t*t*c)/norm(h)]
    for n in (4,16,64):
        summed = np.zeros_like(h)
        for a in (np.arange(n)+.5)/n:
            j = layer.fields(q+a*d)[1]
            summed += np.einsum('btid,btidp->btip',d,j)/n
        result['midpoint'+str(n)] = norm(h-summed)/norm(h)
    return result


def plot(layers,p,d):
    f,l,c = terms(layers[0],p[0],d)
    h,z = downstream(layers,p,d)
    g = s.restrict(layers[1].fields(z)[0])
    rows = [v[0,:,0] for v in (l,l+c,h-f)]+[g[0,:,:,0]]
    fig,axes = plt.subplots(4,4,figsize=(7,7),layout='constrained')
    common = np.abs(rows[:3]).max()
    for axes_row,row,label,limit in zip(axes,rows,['Jδ','Jδ + Q','ΔH','G'],
                                        [common]*3+[np.abs(rows[-1]).max()]):
        for ax,v in zip(axes_row,row):
            ax.imshow(v.reshape(7,7),cmap='RdBu_r',vmin=-limit,vmax=limit)
            ax.set_xticks([])
            ax.set_yticks([])
        axes_row[0].set_ylabel(label,rotation=0,ha='right',va='center')
        axes_row[-1].set_title(f'±{limit:.3f}',loc='right',fontsize=9)
    fig.suptitle('Дуга R · банк 701 · панель 177092 · первая пара\n'
                 'Изменение H № 1 и ограничения G № 1 · окна ↖ ↗ ↙ ↘')
    fig.savefig(out/'curve_tiles.png',dpi=120)
    plt.close(fig)


def main():
    x,y = panels('rank',177091)
    records = {}
    for row in read('visible_geo_unit')['runs']:
        layers,_ = s.setup(row['seed'],True,False)
        p = list(map(np.asarray,row['weights']))
        for key in ('mass','joint'):
            images = x[key][1,:16].reshape(-1,14,14)
            d = first(layers[0],p,images)['delta']
            records[str(row['seed'])+key] = check(layers[0],p[0],d)
            if row['seed']==701 and key=='joint':
                i = int(y[1,0]<0)
                plot(layers,p,d[i:i+1])
    save('curve_check.json',records)


if __name__=='__main__':
    main()
