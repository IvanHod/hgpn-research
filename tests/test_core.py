import unittest
import numpy as np
from src.shapes import render, sample
from src.model import Layer, init, loss_grad, forward


class TestCore(unittest.TestCase):
    def test_strokes(self):
        rows = sample(10, 123, 10)
        x = render(rows, 7)
        np.testing.assert_array_equal(x, render(sample(10, 123, 10), 7))
        self.assertTrue(((x >= 0) & (x <= 1)).all())
        np.testing.assert_array_equal(x.sum((1,2)) == 0, rows[:,0] == 8)
        row = [[0, 0, 0, 0, .6, .25, 1, .7]]
        line = render(row, 7, 21)[0]
        np.testing.assert_allclose(line, line[::-1])
        np.testing.assert_allclose(line, line[:, ::-1])
        self.assertAlmostEqual(line.sum()*4/49, .25*1.2+np.pi*.125**2, delta=.025)
        self.assertLess(abs(x-render(rows, 7, 15)).mean(), .012)

    def test_derivatives_and_period(self):
        for frac in [False, True]:
            layer = Layer(7, [1,2,3,4], frac)
            params = init(layer, 11)
            q = params[0]
            x = render(sample(3, 10), 7).reshape(12,-1)
            y = np.arange(12)%4
            logits = forward(layer, params, x)[0]
            q[:,1] += 2*np.pi
            np.testing.assert_allclose(logits, forward(layer, params, x)[0], atol=1e-12)
            eps = 1e-5
            for i in range(q.shape[1]):
                d = np.zeros_like(q)
                d[:,i] = eps
                numeric = (layer.fields(q+d)[0]-layer.fields(q-d)[0])/(2*eps)
                np.testing.assert_allclose(numeric, layer.fields(q)[1][:,i], atol=1e-8)
            for p, grad in zip(params, loss_grad(layer, params, x, y)[1]):
                for ix in np.ndindex(p.shape):
                    orig = p[ix]
                    p[ix] = orig+eps
                    plus = loss_grad(layer, params, x, y)[0]
                    p[ix] = orig-eps
                    minus = loss_grad(layer, params, x, y)[0]
                    p[ix] = orig
                    self.assertAlmostEqual((plus-minus)/(2*eps), grad[ix], places=7)
