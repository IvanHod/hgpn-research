import unittest
import numpy as np
from src.hierarchy import setup,forward
from src.readouts import extractor,objective,NAMES


class ReadoutTests(unittest.TestCase):
    def test_features(self):
        rng = np.random.default_rng(33)
        x = rng.random((7,14,14))
        layers,p = setup(2,11)
        get = extractor(dict(seed=11,weights=p))
        f = get(x)
        for k,n in zip(NAMES,(96,784,196,48),strict=True):
            self.assertEqual(f[k].shape,(7,n))
            np.testing.assert_allclose(f[k],get(x,k)[k])
        np.testing.assert_allclose(f['second'],forward(layers,p,x)[1][1],atol=1e-12)
        np.testing.assert_allclose(f['first'],forward(layers[:1],p[:2]+[np.zeros((96,4)),p[-1]],x)[1][1],atol=1e-12)

    def test_linear_gradient(self):
        rng = np.random.default_rng(22)
        x,y = rng.normal(size=(8,12)),np.arange(8)%4
        p = [rng.normal(size=(12,4)),rng.normal(size=4)]
        for i,g in enumerate(objective(None,p,x,y)[1]):
            d = rng.normal(size=g.shape)
            def loss(t):
                v = p.copy()
                v[i] = p[i]+t*d
                return objective(None,v,x,y)[0]
            self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(d*g).sum(),places=6)
