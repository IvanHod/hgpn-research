import unittest
import numpy as np
from src.width import subset, Layer, init, forward, select


class WidthTests(unittest.TestCase):
    def test_compensated_pruning(self):
        layer = Layer(7, [1,2,3,4], True)
        params = init(layer, 15)
        x = np.random.default_rng(9).random((30,49))
        f = forward(layer, params, x)[1][2]
        mean = f.mean(0)
        keep = (0,2)
        p = subset(params, keep, mean)
        self.assertEqual(sum(a.size for a in p), 64)
        mask = np.repeat([False,True,False,True], 5)
        f[:,mask] = mean[mask]
        np.testing.assert_allclose(forward(Layer(7,[1,3],True), p, x)[0],
                                   f @ params[2]+params[3], atol=1e-13)

    def test_selection(self):
        a = dict(seed=1, orders=[1,2], method='fit', ce=.5)
        b = dict(a, orders=[2,3], ce=.3)
        c = dict(a, method='prune')
        self.assertEqual(select([a,b,c]), [b,c])
