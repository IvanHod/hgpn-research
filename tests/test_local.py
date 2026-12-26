import unittest
import numpy as np
from src.envelopes import start
from src.model import forward, loss_grad


class LocalTests(unittest.TestCase):
    def test_residual_and_offset(self):
        x = np.random.default_rng(5).random((8,49))
        for mode in ('free','ring_center'):
            layer,p = start(mode+'_local',11)
            q,alpha = p[:2]
            h,j = layer.fields(q)
            z,step,_ = forward(layer,p,x)[1]
            ref = np.einsum('bhp,hdp->bhd',x[:,None,:]-h,j)
            np.testing.assert_allclose(step,ref,atol=1e-13)
            layer.local_error = False
            other = forward(layer,p,x)[1][0]
            np.testing.assert_allclose(z,other-alpha*(j*h[:,None,:]).sum(-1),atol=1e-13)
            d = np.random.default_rng(9).normal(size=q.shape)
            def energy(t):
                return .5*((x[0]-layer.fields(q+t*d)[0])**2).sum()
            self.assertAlmostEqual((energy(-1e-5)-energy(1e-5))/2e-5,(step[0]*d).sum(),places=6)

    def test_outer_gradient(self):
        rng = np.random.default_rng(31)
        x,y = rng.random((12,49)),np.arange(12)%4
        for mode in ('free_local','ring_center_local'):
            layer,p = start(mode,33)
            p[2][:] += rng.normal(0,.1,p[2].shape)
            for i,g in enumerate(loss_grad(layer,p,x,y)[1]):
                d = rng.normal(size=g.shape)
                def loss(t):
                    trial = p.copy()
                    trial[i] = p[i]+t*d
                    return loss_grad(layer,trial,x,y)[0]
                self.assertAlmostEqual((loss(1e-5)-loss(-1e-5))/2e-5,(d*g).sum(),places=6)
