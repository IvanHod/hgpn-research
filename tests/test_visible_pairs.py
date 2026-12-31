import unittest
import numpy as np
from src.visible_pairs import winner, basis, assign, tangent, bank, s, panel
from src.residual_run import query
from src.context_gain import scores, margin


class VisibleTest(unittest.TestCase):
    def test_equivalence_and_blindness(self):
        layers, p = s.setup(701, True, False)
        x = panel(170011, 0)[1][:8]
        b = bank(layers, p, x)
        for h in range(4):
            g, _, index = query(layers, p, b, h)
            q = winner(layers, p, b, h)
            np.testing.assert_allclose(q, g[np.arange(8), h, :, index])
            v = b.copy()
            v[:, h] = 0
            np.testing.assert_allclose(q, winner(layers, p, v, h))
            u = basis(b[:, h])
            raw, _ = scores(g[:, h], u@u.swapaxes(1,2), np.eye(49))
            d = margin(raw[np.arange(8), :, index])
            np.testing.assert_array_equal(assign(q, u, np.arange(8)), d > 0)

    def test_tangent(self):
        rows = np.array([[0., .3, 0, 0, .6, .2, .9, .7],
                         [2., 0, 0, 0, .6, .2, .9, .7]])
        left, right = tangent(rows, 0), tangent(rows, 1)
        self.assertAlmostEqual(left[0], .3)
        self.assertAlmostEqual(left[1]+right[1], np.pi)
        self.assertTrue(0 < right[1] < np.pi/2)

    def test_sign_and_zero(self):
        u = basis(np.stack([np.eye(2)[:, :1], np.eye(2)[:, 1:]]))
        for x, expected in [(np.eye(2), 1.), (-np.eye(2), 1.), (np.zeros((2,2)), .5)]:
            self.assertEqual(assign(x, u, np.arange(2))[0], expected)
