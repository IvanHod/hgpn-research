import unittest
import numpy as np
from src.envelopes import start
from src.model import forward, loss_grad, rate, direction
from src.long_steps import MODES


class ScaleTest(unittest.TestCase):
    def test_half_and_frozen(self):
        rng = np.random.default_rng(42)
        x,y = rng.random((8,49)),np.arange(8)%4
        for mode in MODES:
            layer,p = start(mode,11)
            layer.bounded = True
            p[1][:] = rng.normal(size=p[1].shape)
            layer.rate_limit = .6
            _,(mid,corr,_) = forward(layer,p,x)
            a = rate(layer,p[1])
            g = loss_grad(layer,p,x,y)[1][1]
            d = rng.normal(size=g.shape)
            def loss(t):
                return loss_grad(layer,[p[0],p[1]+t*d,*p[2:]],x,y)[0]
            self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*d).sum(),places=6)
            layer.rate_limit = 1.2
            np.testing.assert_allclose(forward(layer,p,x)[1][0],mid+a*corr,atol=1e-12)
            layer.steps = 2
            np.testing.assert_allclose(forward(layer,p,x)[1][0],
                                       mid+a*direction(layer,mid,x),atol=1e-12)
