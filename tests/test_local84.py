import unittest
import numpy as np
from src.local84 import ARMS, setup, images, training, evaluate, forward
from src.local84_probe import physical_jac, jacobian, conditions


class Local84(unittest.TestCase):
    def test_budget(self):
        ds = images(901)
        for arm in ARMS:
            x, y = training(ds, 901, arm)['train']
            self.assertEqual(x.shape, (1000, 49))
            np.testing.assert_array_equal(y[:800], ds['train'][1])
            np.testing.assert_array_equal(np.bincount(y), [250]*4 if arm == 'base' else [200]*5)

    def test_rejection(self):
        z = np.array([[1., 0, 0, 0, 2], [0., 2, 0, 0, 1]])
        m = evaluate(z, np.array([0, 1]))
        self.assertEqual(m['forced_acc'], 1)
        self.assertEqual(m['macro_recall'], .5)
        self.assertEqual(m['cm'][0][4], 1)

    def test_derivatives(self):
        layer, p = setup(32, 841)
        x = images(902)['test'][0][:3]
        v = np.random.default_rng(19).normal(size=x.shape)
        a, j = jacobian(layer, p, x)
        q = forward(layer, p, x)[1][0]
        def maps(u):
            q, _, phys = forward(layer, p, u)[1]
            return phys, layer.fields(q)[0].reshape(len(u), -1)
        matrices = (physical_jac(q, a), j)
        for m, plus, minus in zip(matrices, maps(x+1e-6*v), maps(x-1e-6*v)):
            np.testing.assert_allclose(np.einsum('bij,bj->bi', m, v),
                                       (plus-minus)/2e-6, atol=1e-7)
        np.testing.assert_allclose(conditions(layer, p, x),
                                   np.column_stack([np.linalg.cond(m) for m in matrices]),
                                   rtol=1e-6)
