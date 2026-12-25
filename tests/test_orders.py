import unittest
import numpy as np
from src.orders import OrderLayer
from src.model import Layer, init, loss_grad


class OrderTests(unittest.TestCase):
    def test_free_reference(self):
        layer = OrderLayer('free')
        q = init(layer, 11)[0]
        for a, b in zip(layer.fields(q), Layer(7, [1,2,3,4], True).fields(q)):
            np.testing.assert_allclose(a, b, atol=1e-14)

    def test_periodicity(self):
        for mode in ('soft', 'fixed', 'free'):
            layer = OrderLayer(mode)
            q = init(layer, 22)[0]
            q[:, 4] += .35
            field, jac = layer.fields(q)
            other, derivative = OrderLayer(mode, cut=True).fields(q)
            self.assertTrue(np.all(field[:,24] == 0))
            if mode == 'free':
                self.assertGreater(np.max(abs(field-other)), .01)
            else:
                np.testing.assert_allclose(field, other, atol=1e-13)
                np.testing.assert_allclose(jac, derivative, atol=1e-13)

    def test_directional_gradient(self):
        rng = np.random.default_rng(3)
        x, y = rng.random((8,49)), np.arange(8)%4
        for mode in ('fixed','soft','free'):
            layer = OrderLayer(mode)
            params = init(layer, 11)
            params[0][:,4] += .27
            grad = loss_grad(layer, params, x, y)[1]
            for i, g in enumerate(grad):
                d = rng.normal(size=g.shape)
                def loss(h):
                    p = params.copy()
                    p[i] = p[i]+h*d
                    return loss_grad(layer, p, x, y)[0]
                self.assertAlmostEqual((loss(1e-5)-loss(-1e-5))/2e-5, (g*d).sum(), places=6)
