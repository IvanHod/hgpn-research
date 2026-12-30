import unittest
import numpy as np
from src import interactions as m
from src.width64 import rules


class WideOutputs(unittest.TestCase):
    def test_projections_and_gradients(self):
        rng = np.random.default_rng(57)
        x,y = rng.random((4,14,14)),np.arange(4)
        for mode in rules:
            layers,p = m.setup(77,8,64,mode)
            p[4] += rng.normal(0,.04,p[4].shape)
            _,(_,z,f,cache) = m.forward(layers,p,x)
            self.assertEqual(z.shape,(4,64,6))
            self.assertEqual(f.shape,(4,384))
            self.assertEqual(cache[2].shape,(4,4,8,64,6))
            a = cache[-1]
            self.assertEqual(a.shape,(4,32,64))
            self.assertTrue((a>0).all())
            np.testing.assert_allclose(a.sum(1),1)
            for i,g in enumerate(m.backward(layers,p,x,y)[1]):
                v = rng.normal(size=g.shape)
                def loss(e):
                    trial = p.copy()
                    trial[i] = p[i]+e*v
                    return m.backward(layers,trial,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)
