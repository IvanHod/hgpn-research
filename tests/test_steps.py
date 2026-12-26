import unittest
import numpy as np
from src.envelopes import start
from src.model import loss_grad, rate, forward


class Steps(unittest.TestCase):
    def test_steps(self):
        rng = np.random.default_rng(7)
        x,y = rng.random((5,49)),np.arange(5)%4
        for mode in ('free','free_local','ring_center','ring_center_local'):
            layer,p = start(mode,22)
            layer.bounded = True
            p[1] = rng.normal(size=p[1].shape)
            p[2] += rng.normal(0,.1,p[2].shape)
            for layer.steps in (1,2):
                a = rate(layer,p[1])
                self.assertTrue(((a>0)&(a<1.2/layer.steps)).all())
                q = p[0]
                for _ in range(layer.steps):
                    h,j = layer.fields(q)
                    residual = x[:,None,:]-(h if layer.local_error else 0)
                    q = q+a*(j*residual[:,:,None,:]).sum(-1)
                np.testing.assert_allclose(q,forward(layer,p,x)[1][0],atol=1e-12)
                for i,g in enumerate(loss_grad(layer,p,x,y)[1]):
                    d = rng.normal(size=g.shape)
                    def loss(t):
                        v = p.copy()
                        v[i] = p[i]+t*d
                        return loss_grad(layer,v,x,y)[0]
                    self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(d*g).sum(),places=6)
