"""Cycle 73. Factorial layout tests with frozen local banks."""
import numpy as np
from .rank_probe import s


def layouts(layer, q):
    f,j = layer.fields(q)
    g = s.restrict(f)
    jac = s.restrict(j.swapaxes(0,1))
    yield 'original',g,jac
    for axis,dim in [('x',1),('y',0)]:
        def flip(n):
            return np.flip(np.arange(n*n).reshape(n,n),dim).ravel()
        w,i = flip(2),flip(7)
        yield axis+'_swap',g[w],jac[:,w]
        yield axis+'_local',g[:,i],jac[:,:,i]
        yield axis+'_mirror',g[w][:,i],jac[:,w][:,:,i]


def adapt(op,g,jac,p,geo=True):
    # Same operator for every layout, with analytic field derivative.
    pg = op@g
    n = (g*pg).sum(-2)
    _,dn,de = s.joint(n,(g*g).sum(-2),geo)
    dg = 2*(pg*dn[...,None,:]+g*de[...,None,:])
    step = np.einsum('btpo,dtpo->bod',dg,jac)
    return p[2]+4*s.sigmoid(p[3])*step


def contrast(a,axis):
    return (a['original']+a[axis+'_mirror']-a[axis+'_swap']-a[axis+'_local'])/2
