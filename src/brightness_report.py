"""Seed and stratified pair bootstrap, conditional on the calibration panel."""
import sys
import numpy as np
from .brightness_run import MODES, out
from .run import save


def correct(x):
    return np.where(abs(x)<1e-10,.5,x>0)


def bootstrap(z,group):
    rng = np.random.default_rng(175)
    index = np.arange(4)[:,None]*4+(z['y'][1:]>0)
    if group!='ordinary':
        index += 2*(z['delta'][4 if group=='rank' else 0,1:]>0)
    weights = np.zeros((3000,512))
    for label in np.unique(index):
        ids = np.flatnonzero(index.ravel()==label)
        weights[:,ids] = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),3000)/512
    seeds = rng.integers(6,size=(3000,6))
    def stats(a):
        r = weights@a.reshape(6,512).T
        means = np.take_along_axis(r,seeds,1).mean(1)
        return dict(mean=a.mean(),by_seed=a.mean((1,2)).tolist(),by_panel=a.mean((0,2)).tolist(),
                    ci=np.quantile(means,[.025,.975]).tolist())
    return stats


def report(group):
    z = dict(np.load(out/f'brightness_{group}.npz'))
    assert list(z['modes'])==list(MODES)
    stats = bootstrap(z,group)
    doc = {k:z[k].tolist() for k in ['ids','seeds','connected','cpu','peak']}
    d = {k:correct(a) for k,a in z.items() if a.ndim==5}
    for a in d.values():
        np.testing.assert_array_equal(a[:,0,0],a[:,0,1])
    d['random'] = np.mean([d.pop(f'r{i}') for i in range(5)],0)
    d['G_minus_random'] = d['G']-d['random']
    d['G_minus_P'] = d['G']-d['P']
    d['only_G_wrong'] = (1-d['G'])*d['pixel']
    d['only_pixel_wrong'] = d['G']*(1-d['pixel'])
    for k,v in d.items():
        row = {}
        for j,method in enumerate(['refit','transfer']):
            a,b,c,r,f = v[:,:,j].transpose(1,0,2,3)
            changes = dict(blur_raw=b-a,joint_blur=f-b,joint_raw=f-a,
                           mass_blur=c-b,joint_mass=f-c,rank_raw=r-a,
                           interaction=(f-b)-(r-a),lost=a*(1-f),gained=f*(1-a))
            if k not in ('G','pixel','H','P'):
                del changes['lost'],changes['gained']
            row[method] = {key:stats(t) for key,t in changes.items()}
            row[method].update({m:stats(v[:,i,j]) for i,m in enumerate(MODES)})
        row['refit_gain'] = {m:stats(v[:,i,0]-v[:,i,1]) for i,m in enumerate(MODES)}
        doc[k] = row
    doc['radius'] = {m:dict(gap=abs(a[1:]).mean(),
                            hit=correct(np.sign(a[0].mean())*a[1:]).mean())
                     for m,a in zip(MODES,z['delta'])}
    save('brightness_'+group+'.json',doc)
    for k in ['pixel','H','B','P','random','local','joint_score','G','head']:
        print(group,k,np.round([doc[k]['refit'][m]['mean'] for m in MODES],4))
    for k in ['blur_raw','joint_blur','joint_raw','mass_blur','joint_mass']:
        r = doc['G']['refit'][k]
        print(k,np.round([r['mean'],*r['ci']],4))


if __name__=='__main__':
    report(sys.argv[1])
