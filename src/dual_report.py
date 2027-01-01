"""Paired seed/pair bootstrap with joint radius sign and order strata."""
import sys
import numpy as np
from .brightness_report import correct,save
from .run import out


def bootstrap(y,d,dual):
    rng = np.random.default_rng(178)
    label = 8*np.arange(4)[:,None]+(y[1:]>0)
    if dual:
        label += 2*(d[1:,:,0]>0)+4*(d[1:,:,1]>0)
    w = np.zeros((3000,512))
    for i in np.unique(label):
        idx = np.flatnonzero(label.ravel()==i)
        n = len(idx)
        w[:,idx] = rng.multinomial(n,np.full(n,1/n),len(w))/512
    seeds = rng.integers(6,size=(len(w),6))
    def stats(a):
        means = np.take_along_axis(w@a.reshape(6,512).T,seeds,axis=1).mean(1)
        return dict(mean=a.mean(),by_seed=a.mean((1,2)).tolist(),by_panel=a.mean((0,2)).tolist(),
                    ci=np.quantile(means,[.025,.975]).tolist())
    return stats


def report(name):
    z = dict(np.load(out/f'dual_{name}.npz'))
    doc = {k:z[k].tolist() for k in ('base','seeds','cpu')}
    for group in ('dual','ordinary'):
        d = z[group+'_radius']
        stats = bootstrap(z[group+'_y'],d,group=='dual')
        r = doc[group] = dict(radius=correct(d[1:]*np.sign(d[0].mean(0))).mean((0,1)).tolist())
        print(group,r['radius'])
        for mode in 'MR':
            tag = group+'_'+mode+'_'
            row = r[mode] = {k:z[tag+k].tolist() for k in ('rank','condition')}
            print(mode,np.sum(row['rank'],axis=0),np.max(row['condition'],axis=0))
            hits = {}
            for k in ('pixel','H','span','ridge','score','G'):
                a,b,c,*transfer = correct(z[tag+k]).swapaxes(0,1)
                hits[k] = a
                values = dict(original=a,shuffle=b,fixed=c,drop=a-b,lost=a*(1-b),gained=b*(1-a))
                if transfer:
                    values.update(transfer=transfer[0],gap=a-transfer[0])
                item = row[k] = {key:stats(v) for key,v in values.items()}
                print(k,np.round(100*np.array([a.mean(),b.mean(),c.mean(),a.mean()-b.mean(),
                                                *item['drop']['ci'],*[v.mean() for v in transfer]]),2))
            for k,ref in [('span','H'),('ridge','span'),('G','ridge'),('G','score')]:
                row[k+'_minus_'+ref] = stats(hits[k]-hits[ref])
        for k in hits:
            a,b = [correct(z[group+'_'+m+'_'+k][:,0]) for m in 'MR']
            r[k+'_change'] = stats(b-a)
    save(f'dual_{name}.json',doc)


if __name__=='__main__':
    report(sys.argv[1])
