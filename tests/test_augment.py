import unittest
import numpy as np
from src.augment import RandomTurns
from src.quarter import raster


class Augment(unittest.TestCase):
    def test_order_and_stream(self):
        x = np.arange(19*196).reshape(19,14,14)
        original = x.copy()
        t = RandomTurns(91)
        codes = np.random.default_rng(91).integers(4,size=len(x))
        y = np.concatenate([t(x[:8]),t(x[8:])])
        for i,k in enumerate(codes):
            np.testing.assert_array_equal(y[i],raster(x[i:i+1],k)[0])
        np.testing.assert_array_equal(t.counts,np.bincount(codes,minlength=4))
        np.testing.assert_array_equal(x,original)
        np.testing.assert_array_equal(y,RandomTurns(91)(x))

    def test_single(self):
        t = RandomTurns(42)
        x = np.ones((1,14,14))
        np.testing.assert_array_equal(x,t(x))
        self.assertEqual(t.counts.sum(),1)
