import unittest
import numpy as np
from src.probes import Probes, Carrier, start, forward, compressed
from src.model import loss_grad


class ProbeTests(unittest.TestCase):
    def test_direct(self):
        x = np.random.default_rng(3).random((8,49))
        for kind in ('cycle','rotated','unit'):
            layer = Probes(kind)
            _,p = start('ring_center',11)
            bank = layer.fields(p[0])[1]
            for i in range(6):
                q = p[0].copy()
                q[:,1] += i*np.pi/3+(np.pi/6 if kind=='rotated' else 0)
                h = Carrier('ring_center').fields(q)[0]
                if kind=='unit':
                    h /= np.sqrt((h*h).sum(-1,keepdims=True)+1e-12)
                np.testing.assert_allclose(bank[:,i],h,atol=1e-13)
            np.testing.assert_allclose(forward(layer,p,x)[0],compressed(layer,p,x),atol=1e-13)
            self.assertTrue((np.linalg.matrix_rank(bank)==2).all())

    def test_gradient(self):
        rng = np.random.default_rng(8)
        x,y = rng.random((8,49)),np.arange(8)%4
        for kind in ('cycle','rotated','unit'):
            layer = Probes(kind)
            _,p = start('ring_center',22)
            p[2] += rng.normal(0,.2,p[2].shape)
            for i,g in enumerate(loss_grad(layer,p,x,y)[1]):
                d = rng.normal(size=g.shape)
                def loss(t):
                    v = p.copy()
                    v[i] = p[i]+t*d
                    return loss_grad(layer,v,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*d).sum(),places=6)
