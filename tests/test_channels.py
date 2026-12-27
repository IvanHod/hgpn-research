import unittest
import numpy as np
from src.hierarchy import setup,forward,backward,channels
from src.hierarchy_inference import compile_forward


class Channels(unittest.TestCase):
    def test_shared_mix(self):
        layers,p = setup(2,11)
        rng = np.random.default_rng(4)
        x,y = rng.random((8,14,14)),np.arange(8)%4
        base = forward(layers,p,x)[0]
        p.insert(4,np.zeros(4))
        np.testing.assert_allclose(forward(layers,p,x)[0],base,atol=1e-12)
        p[4][:] = rng.normal(size=4)
        np.testing.assert_allclose(channels(p[4]),channels(p[4]+100))
        self.assertAlmostEqual(channels(p[4]).sum(),1)
        np.testing.assert_allclose(compile_forward(layers,p)(x),forward(layers,p,x)[0],atol=1e-12)
        for i,g in enumerate(backward(layers,p,x,y)[1]):
            d = rng.normal(size=g.shape)
            def loss(t):
                v = p.copy()
                v[i] = p[i]+t*d
                z = forward(layers,v,x)[0]
                return (np.logaddexp.reduce(z,axis=1)-z[np.arange(8),y]).mean()
            self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*d).sum(),places=6)
