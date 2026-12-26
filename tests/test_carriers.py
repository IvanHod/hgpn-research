import unittest
import numpy as np
from src.carriers import start
from src.model import loss_grad, forward


class CarrierTests(unittest.TestCase):
    def test_initial_equivalence(self):
        x = np.random.default_rng(7).random((9,49))
        ref = forward(*start('free',11),x)[0]
        for mode in ('phase','radial'):
            np.testing.assert_allclose(forward(*start(mode,11),x)[0],ref,atol=1e-13)

    def test_derivatives(self):
        rng = np.random.default_rng(75)
        x,y = rng.random((12,49)),np.arange(12)%4
        for mode in ('phase','radial','gabor'):
            layer,params = start(mode,22)
            q = params[0]
            q[:,5] += .45
            params[2][:] += rng.normal(0,.05,params[2].shape)
            jac = layer.fields(q)[1]
            for i in range(6):
                d = np.zeros_like(q)
                d[:,i] = 1e-5
                fd = (layer.fields(q+d)[0]-layer.fields(q-d)[0])/2e-5
                np.testing.assert_allclose(fd,jac[:,i],atol=1e-8)
            gradients = loss_grad(layer,params,x,y)[1]
            for i,g in enumerate(gradients):
                d = rng.normal(size=g.shape)
                def loss(h):
                    p = params.copy()
                    p[i] = p[i]+h*d
                    return loss_grad(layer,p,x,y)[0]
                self.assertAlmostEqual((loss(1e-5)-loss(-1e-5))/2e-5,(g*d).sum(),places=6)
