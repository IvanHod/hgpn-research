"""RMSE and exact partner decomposition for AA, AB, BA, BB families."""
import numpy as np
from .edge_decode_run import quantities,read,out,save


def decompose(err):
    # (banks, conditions, samples, side, response). Hold one side fixed.
    q = err.reshape(*err.shape[:2],-1,2,2,2,4)
    by_side = [q[...,0,:],q[...,1,:].swapaxes(-2,-3)]
    e = np.stack(by_side,axis=3)
    partner = e.var(axis=-2)
    fixed = e.mean(axis=-2)**2
    np.testing.assert_allclose((fixed+partner).mean((2,3,4)),(err**2).mean((2,3)),atol=1e-12)
    return fixed.mean((3,4)),partner.mean((3,4))


def summary(err):
    fixed,other = decompose(err)
    mse = fixed+other
    return dict(rmse=np.sqrt(mse.mean((0,2))).tolist(),
                seed_sd=np.sqrt(mse.mean(2)).std(0).tolist(),
                partner_fraction=(other.mean((0,2))/mse.mean((0,2))).tolist(),
                gap=np.sqrt(mse[:,:,::2].mean((0,2))).tolist(),
                bend=np.sqrt(mse[:,:,1::2].mean((0,2))).tolist())


def interval(a,b):
    rng = np.random.default_rng(181)
    results = []
    for v in (a,b):
        mse = (v*v).mean(2).reshape(2,3,128,4,4).mean(3)
        results.append(mse)
    weights = []
    for _ in range(2):
        w = np.zeros((2000,128))
        for j in range(8):
            w[:,j::8] = rng.multinomial(16,np.full(16,1/16),len(w))/128
        weights.append((w,rng.integers(3,size=(len(w),3))))
    def sample(mse):
        draws = []
        for z,(w,idx) in zip(mse,weights):
            r = np.einsum('nf,sfk->nsk',w,z)
            draws.append(np.take_along_axis(r,idx[...,None],axis=1).mean(1))
        return np.sqrt(np.mean(draws,0))
    diff = sample(results[0])-sample(results[1])
    return np.quantile(diff,[.025,.975],axis=0).T.tolist()


def main():
    tags = ['first','repeat']
    inputs = [dict(np.load(out/f'edge_{t}.npz')) for t in tags]
    scale = dict(np.load(out/'seam81_scale.npz'))
    report = dict(targets=['first','second','join','slope'],modes=['clean','transfer','refit'],
                  sizes=scale['sizes'].tolist(),intervals={})
    errors = {}
    for mode in ('geo','sum','init','scale'):
        row = report[mode] = {}
        for k in ('edge','pixel','delta','H','span','ridge','score','step','G'):
            if mode=='scale':
                pairs = [(scale[t+'_'+k],scale[t+'_target']) for t in tags]
            else:
                pairs = [(z[mode+'_'+k],z['target']) for z in inputs]
            err = np.concatenate([quantities(a)-quantities(y) for a,y in pairs])
            errors[mode+'_'+k] = err
            row[k] = summary(err)
            if mode in ('geo','scale'):
                print(mode,k,np.round(np.array(row[k]['rmse'])[:,2:],3).tolist(),
                      'partner',np.round(row[k]['partner_fraction'][-1][2:],3))
    for a,i,b,j in [('geo_H',2,'geo_delta',2),('geo_ridge',2,'geo_H',2),
                    ('geo_step',2,'geo_ridge',2),('geo_step',2,'init_step',2),
                    ('geo_step',2,'sum_step',2),('scale_step',2,'scale_step',1),
                    ('scale_H',2,'scale_H',1)]:
        ci = interval(errors[a][:,i],errors[b][:,j])
        report['intervals'][f'{a}{i}-{b}{j}'] = ci
        print(a,b,np.round(ci[2:],3).tolist())
    report['cpu'] = [sum(sum(read('edge_'+t)[m]['cpu']) for m in ['init','geo','sum']) for t in tags]
    report['scale_cpu'] = sum(scale[t+'_cpu'].sum() for t in tags)
    save('seam81_summary.json',report)


if __name__=='__main__':
    main()
