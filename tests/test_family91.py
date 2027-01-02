import unittest
import numpy as np
from src.family91 import DIMS, setup, model, forward
from src.model import loss_grad


class Families(unittest.TestCase):
    def test_derivatives(self):
        x = np.random.default_rng(5).random((8,25))
        for kind,d in DIMS.items():
            layer,p = setup(kind,2,911)
            p[0] += np.random.default_rng(11).normal(0,.3,p[0].shape)
            q = p[0]
            h,j = layer.fields(q)
            self.assertEqual(j.shape,(2,d,25))
            self.assertLessEqual(abs(h).max(),1)
            if kind in ('polar','beta'):
                np.testing.assert_array_equal(h[:,12],0)
            eps = 1e-5
            for k in range(d):
                step = eps*np.eye(d)[k]
                diff = (layer.fields(q+step)[0]-layer.fields(q-step)[0])/(2*eps)
                np.testing.assert_allclose(diff,j[:,k],atol=1e-8)
            y = np.arange(8)%4
            _,grads = loss_grad(layer,p,x,y)
            for a,g in zip(p,grads):
                delta = np.random.default_rng(14).normal(size=a.shape)
                def ce(sign):
                    params = [b+sign*eps*delta if b is a else b for b in p]
                    z = forward(layer,params,x)[0]
                    return (np.logaddexp.reduce(z,1)-z[np.arange(8),y]).mean()
                self.assertAlmostEqual((ce(1)-ce(-1))/(2*eps),(delta*g).sum(),places=6)

    def test_initial(self):
        for w in (2,4):
            layer,p = model(w,913)
            x = np.eye(25)
            a,b = setup('ring',w,913)
            np.testing.assert_array_equal(forward(layer,p,x)[0],forward(a,b,x)[0])
            for group in [('gabor','free','ellipse'),('polar','beta')]:
                fields = [l.fields(params[0])[0] for l,params in (setup(k,w,913) for k in group)]
                for h in fields[1:]:
                    np.testing.assert_allclose(fields[0],h,atol=1e-14)
