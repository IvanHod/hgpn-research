import unittest
import numpy as np
from src.residual import sequential, backward, setup, forward, project


class ResidualTests(unittest.TestCase):
    def test_chain(self):
        rng = np.random.default_rng(23)
        x,y = rng.random((8,49)),np.arange(8)%4
        for name in ('ascending','descending'):
            layer,p = setup(name,22)
            p[2] += rng.normal(0,.1,p[2].shape)
            z,(q,_,_,cache,r) = sequential(layer,p,x,True)
            np.testing.assert_allclose(z,sequential(layer,p,x)[0])
            i = layer.order[0]
            np.testing.assert_allclose(q[:,i],forward(layer,p,x)[1][0][:,i])
            for (_,old,_,update),new in zip(cache,[v[1] for v in cache[1:]]+[r],strict=True):
                self.assertTrue(((new**2).sum(1)<=(old**2).sum(1)+1e-12).all())
                h,_,scale,_ = update
                np.testing.assert_allclose((new*h).sum(1),1e-8*scale[:,0],atol=1e-12)
            for i,g in enumerate(backward(layer,p,x,y)[1]):
                d = rng.normal(size=g.shape)
                def loss(t):
                    v = p.copy()
                    v[i] = p[i]+t*d
                    return backward(layer,v,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*d).sum(),places=6)

    def test_zero_field(self):
        a = np.ones((3,49))
        np.testing.assert_array_equal(project(a,0*a)[0],a)
