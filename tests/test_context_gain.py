import unittest
import numpy as np
from src.context_gain import scores, evaluate, margin


class TestContext(unittest.TestCase):
    def test_cancel_and_switch(self):
        # Two orthogonal target spaces, different query banks.
        g = np.array([[[1., 0.], [0., .6], [0., .8]], [[0., 0.], [1., 1.], [0., 0.]]])
        p = np.array([np.diag([1., 0., 0.]), np.diag([0., 1., 0.])])
        a, b = scores(g, p, np.diag([.1, 0., .9]))
        r = evaluate(a, b, np.array([0, 1]))
        self.assertGreater(r['switch'][0], 0)
        self.assertNotAlmostEqual(r['max_margin'][0], r['gain_margin'][0])
        np.testing.assert_allclose(margin(a.mean(2)), -margin(a[:, ::-1].mean(2)))

    def test_null_and_scale(self):
        g = np.ones((2, 3, 4))
        p = np.stack([np.eye(3), np.zeros((3, 3))])
        for scale in [0., -3.]:
            a, b = scores(g*scale, p, np.eye(3)/2)
            self.assertEqual(evaluate(a, b, np.zeros(2, int))['gain'][0], .5)
            np.testing.assert_allclose(a[:, 0, 0], [float(scale != 0), 0])
