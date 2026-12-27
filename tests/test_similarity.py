import unittest
import numpy as np
from src.similarity import penalty, objective, h


class Similarity(unittest.TestCase):
    def test_fields(self):
        for x in (np.zeros((1,4,4)),np.eye(4)[None]):
            v,g = penalty(x)
            self.assertEqual(v,0)
            np.testing.assert_array_equal(g,0)
        self.assertGreater(penalty(np.ones((1,4,4)))[0],.9)

    def test_gradient(self):
        layers,p = h.setup(1,11)
        rng = np.random.default_rng(24)
        x,y = rng.random((4,14,14)),np.arange(4)
        self.assertEqual(objective(layers,p,x,y,0)[0],h.backward(layers,p,x,y)[0])
        for j,g in enumerate(objective(layers,p,x,y,1)[1]):
            v = rng.normal(size=g.shape)
            def loss(e):
                q = p.copy()
                q[j] = p[j]+e*v
                return objective(layers,q,x,y,1)[0]
            self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=6)
