import unittest
import numpy as np
from src import interactions as m
from src.place import variants
from src.place_energy import dynamic
from src.place_split import split_modes
from src.place_sign import signed


class Position(unittest.TestCase):
    def test_label_bias(self):
        rng = np.random.default_rng(58)
        x,y = rng.random((4,14,14)),np.arange(4)
        for w,o,k in variants+dynamic+split_modes+signed:
            layers,p = m.setup(77,w,o,k)
            ref,q = m.setup(77,w,o,'dualchange')
            np.testing.assert_array_equal(m.forward(layers,p,x)[0],m.forward(ref,q,x)[0])
            p[4] += rng.normal(0,.1,p[4].shape)
            p[5] += rng.normal(0,.2,p[5].shape)
            cache = m.forward(layers,p,x)[1][-1]
            r,(beta,src),corr,a = cache[2],cache[4],cache[5],cache[6]
            idx = rng.permutation(4*w)
            rp = r.reshape(4,4*w,o,6)[:,idx].reshape(r.shape)
            perm = m.aggregate(rp,(beta,src[:,idx]),bias=m.score_bias(layers,p,idx))[0]
            np.testing.assert_allclose(perm,corr,atol=1e-12)
            plain = m.aggregate(r,(beta,src))[1]
            basis,coef,*tail = m.score_bias(layers,p)
            gate = 1.
            if tail:
                energy = (r*r).sum(-1).reshape(4,4*w,o)
                gate = energy/(1+energy)
            if layers[1].projection:
                base,slope = np.split(coef,2,axis=1)
                z = r[...,0].reshape(4,4*w,o)/np.sqrt(1+energy)
                if layers[1].projection=='absolute':
                    z = np.abs(z)
                expected = plain*np.exp(basis@base.T+z*(basis@slope.T))
            elif tail==['split']:
                base,slope = np.split(coef,2,axis=1)
                # Independent reference via the weak and strong endpoints.
                expected = plain*np.exp((1-gate)*(basis@(base-slope).T)+gate*(basis@(base+slope).T))
            else:
                expected = plain*np.exp(gate*(basis@coef.T))
            np.testing.assert_allclose(a,expected/expected.sum(1,keepdims=True))
            self.assertTrue(np.all(a>0))
            for i,g in enumerate(m.backward(layers,p,x,y)[1]):
                v = rng.normal(size=g.shape)
                def loss(e):
                    trial = p.copy()
                    trial[i] = p[i]+e*v
                    return m.backward(layers,trial,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)

    def test_zero_energy(self):
        rng = np.random.default_rng(59)
        l,p = m.setup(77,8,32,'energyplace')
        p[5][:] = rng.normal(size=p[5].shape)
        cache = m.forward(l,p,rng.random((2,14,14)))[1][-1]
        r,params = cache[2].copy(),cache[4]
        r[:,0,0] = 0
        bias = m.score_bias(l,p)
        corr,a = m.aggregate(r,params,bias=bias)
        dc = rng.normal(size=corr.shape)
        dr = m.pullback(r,params,a,corr,dc,bias=bias)[0].reshape(r.shape)
        v = np.zeros_like(r)
        v[:,0,0] = rng.normal(size=v[:,0,0].shape)
        def objective(e):
            return (dc*m.aggregate(r+e*v,params,bias=bias)[0]).sum()
        self.assertAlmostEqual((objective(1e-6)-objective(-1e-6))/2e-6,(dr*v).sum(),places=5)
        zero,weights = m.aggregate(0*r,params,bias=bias)
        np.testing.assert_array_equal(zero,0)
        np.testing.assert_array_equal(weights,m.aggregate(0*r,params)[1])

    def test_split_limits(self):
        rng = np.random.default_rng(60)
        l,p = m.setup(77,8,32,'splitplace')
        cache = m.forward(l,p,rng.random((2,14,14)))[1][-1]
        r,params = cache[2],cache[4]
        basis = l[1].basis
        c = rng.normal(size=(32,3))
        for values in [r,0*r]:
            for ref,coef in [((basis,c),np.hstack((c,0*c))),
                             ((basis,c,'energy'),np.hstack((c,c))/2)]:
                expected = m.aggregate(values,params,bias=ref)
                bias = (basis,coef,'split')
                corr,a = m.aggregate(values,params,bias=bias)
                np.testing.assert_allclose(a,expected[1],atol=1e-12)
                dc = rng.normal(size=corr.shape)
                dr = m.pullback(values,params,a,corr,dc,bias=bias)[0]
                other = m.pullback(values,params,expected[1],expected[0],dc,bias=ref)[0]
                np.testing.assert_allclose(dr,other,atol=1e-12)

    def test_amplitude_parity(self):
        rng = np.random.default_rng(61)
        v = rng.normal(size=(20,6))
        v[0] = 0
        v[1,0] = 0
        direction = rng.normal(size=v.shape)
        for kind,parity in [('signed',-1),('absolute',1)]:
            z,dz = m.amplitude_gate(v,kind,True)
            np.testing.assert_allclose(m.amplitude_gate(-v,kind),parity*z)
            self.assertTrue(np.all(np.abs(z)<1))
            diff = (m.amplitude_gate(v+1e-6*direction,kind)-
                    m.amplitude_gate(v-1e-6*direction,kind))/2e-6
            np.testing.assert_allclose(diff,(direction*dz).sum(-1),atol=1e-6)
