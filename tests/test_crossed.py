import unittest
from unittest.mock import patch
import numpy as np
from src.orders import OrderLayer, fit, cfg
from src.model import init


class CrossedTests(unittest.TestCase):
    def test_center_only(self):
        layer = OrderLayer('soft', center=True)
        q = init(layer, 77)[0]
        for c, angle in [('half_pi', np.pi/2), ('pi', np.pi)]:
            other = OrderLayer('soft', center=c)
            self.assertEqual(other.t[24], angle)
            for a, b in zip(layer.fields(q), other.fields(q)):
                np.testing.assert_array_equal(a[..., layer.r > 0], b[..., layer.r > 0])
                self.assertFalse(np.allclose(a[..., 24], b[..., 24]))

    def test_shuffle_default(self):
        layer = OrderLayer('free')
        pair = np.random.default_rng(4).random((200, 49)), np.arange(200)%4
        with patch.dict(cfg, epochs=2):
            def weights(seed):
                return fit(layer, 11, dict(train=pair, val=pair), shuffle_seed=seed)[0][0]
            np.testing.assert_array_equal(weights(None), weights(11))
            self.assertFalse(np.allclose(weights(None), weights(17001)))
