"""Numerical checks for the shared cut. Interpolation is diagnostic only."""
import numpy as np
from .common_cut import sample,s,operators,prepare,sides
from .transfer_run import panels,model,seeds,save


def errors(layer,q,tile=None):
    def val(d):
        return sample(layer,q,d,tile)
    true = val(0)
    def relative(v):
        return np.linalg.norm(v-true)/np.linalg.norm(true)
    # Symmetric interpolation uses mathematical continuation beyond the
    # local support. Only the one-sided extrapolation uses grid data alone.
    return dict(center=relative(val(.5)),extrap=relative(1.5*val(.5)-.5*val(1.5)),
                interpolation=[relative((val(d)+val(-d))/2) for d in (.5,.25,.125,.0625)])


def query(layers,p,b,h):
    v = np.delete(np.arange(4),h)
    field,jac = layers[1].fields(p[2])
    g = s.restrict(field)[v]
    j = s.restrict(jac.swapaxes(0,1))[:,v]
    dg = s.fit_score(b[:,v],g,True)[1]
    q = p[2]+4*s.sigmoid(p[3])*np.einsum('btpo,dtpo->bod',dg,j)
    np.testing.assert_allclose(s.restrict(layers[1].fields(q)[0]),prepare(layers,p,b,h)[1][1])
    return q


def check(layers,p,x):
    b,op = operators(layers,p,x)
    local = s.h.adapt(layers[0],p[0],p[1],x.reshape(-1,49))[0]
    q = query(layers,p,b,3)
    values = [sample(layers[1],q,tile=h) for h in range(4)]
    mismatch = max(np.max(abs(values[h][:,a]-values[k][:,c]))
                   for h,a,k,c in [(0,1,1,0),(2,1,3,0),(0,3,2,2),(1,3,3,2)])
    assert mismatch<1e-12
    g = s.restrict(layers[1].fields(q)[0])
    # Inspect both correctly assigned projections at the hidden corner.
    a,r = sides(op,g,3)
    v = np.stack([a[:,0],r[np.arange(len(x)),np.arange(len(x))%2]])
    return dict(H=errors(layers[0],local),G=errors(layers[1],q,3),max_gap=mismatch,
                projection=[np.linalg.norm(v[:,:,i]-v[:,:,1])/np.linalg.norm(v[:,:,1])
                            for i in [0,2]])


if __name__=='__main__':
    x = next(x[:16] for label,name,x in panels(167001,128) if label==2 and name=='matched')
    rows = [dict(source=source,seed=seed,**check(*model(source,seed),x))
            for source in ('init','AC','AD') for seed in seeds]
    save('cut_check.json',rows)
    for k in ('H','G'):
        print(k,np.mean([[a[k]['center'],a[k]['extrap'],*a[k]['interpolation']] for a in rows],0))
    print(max(a['max_gap'] for a in rows),np.mean([a['projection'] for a in rows],0))
