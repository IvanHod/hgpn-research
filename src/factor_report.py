"""Paired resampling of banks and four-image blocks within test panels."""
import numpy as np
from .pair_factor import out
from .run import save
from .axis_probe import contrast


def bootstrap():
    rng = np.random.default_rng(174)
    b = rng.integers(6,size=(4000,6))
    weights = rng.multinomial(64,np.full(64,1/64),(4000,6)).reshape(4000,-1)/384
    def stats(a):
        # seed x test panel x pair
        a = np.broadcast_to(a,(6,6,128))
        blocks = a.reshape(6,384,2).mean(-1)
        means = weights@blocks.T
        res = np.take_along_axis(means,b,axis=1).mean(1)
        return dict(mean=a.mean(),ci=np.quantile(res,[.025,.975]).tolist(),
                    by_seed=a.mean((1,2)).tolist(),by_panel=a.mean((0,2)).tolist())
    return stats


def correct(a):
    return np.where(abs(a)<1e-10,.5,a>0)


def report(stage):
    z = dict(np.load(out/f'factor_{stage}.npz'))
    stats = bootstrap()
    doc = dict(ids=z['ids'].tolist(),seeds=z['seeds'].tolist())
    cells = {}
    for mode in ['raw','rank']:
        doc[mode] = dict(cpu=z[mode+'_cpu'].tolist(),connected=float(z[mode+'_connected']))
        for i,kind in enumerate(['near','exchange']):
            key = mode+'_'+kind
            a = {k[len(mode)+1:]:correct(v[:,i,i]) for k,v in z.items()
                 if k.startswith(mode+'_') and v.ndim==5}
            g = a['original']
            pixel = correct(z[mode+'_pixel'][i,i])
            radius = z[mode+'_radius'][i,1:]
            mass = z[mode+'_mass'][i,1:]
            x,y = (contrast(a,axis) for axis in 'xy')
            errors = (1-g)*pixel
            v = dict(G=g, pixel=pixel,initial=a['initial'],learned=g-a['initial'],
                     Cx=x,Cy=y,C=(x+y)/2,only_G_wrong=errors,
                     only_pixel_wrong=g*(1-pixel),both_wrong=(1-g)*(1-pixel),
                     fixed=correct(z[mode+'_original'][:,0,i]),
                     radial=correct(radius),radius_gap=abs(radius),mass_gap=abs(mass))
            cells[key] = v
            doc[key] = {k:stats(t) for k,t in v.items()}
            # Counts of banks disagreeing with a correct pixel readout per pair.
            counts = (errors>.5).sum(0)
            doc[key]['error_counts'] = np.bincount(counts.ravel(),minlength=7).tolist()
            for name,mask in [('only_G',errors),('both_correct',g*pixel)]:
                doc[key][name] = dict(radius=float((mask*abs(radius)).sum()/mask.sum()),
                                      raw_mass=float((mask*abs(z['raw_mass'][i,1:])).sum()/mask.sum()))
            print(key, [round(float(v[k].mean()),4) for k in v],doc[key]['error_counts'])
    doc['effects'] = {}
    for k in ['G','C','learned','pixel','fixed','only_G_wrong']:
        a,b,c,d = [cells[key][k] for key in ('raw_near','raw_exchange','rank_near','rank_exchange')]
        effects = dict(exchange_raw=b-a,exchange_rank=d-c,rank_near=c-a,
                       rank_exchange=d-b,interaction=(d-c)-(b-a))
        doc['effects'][k] = {name:stats(v) for name,v in effects.items()}
    save('factor_'+stage+'.json',doc)


if __name__=='__main__':
    import sys
    report(sys.argv[1])
