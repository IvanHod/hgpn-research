import unittest
import numpy as np
from src.mixed import inside, training


class TestMixed(unittest.TestCase):
    def test_stratified(self):
        base, mix, wide = map(training, [0, .5, 1])
        changed = mix[:, 2] != base[:, 2]
        np.testing.assert_array_equal(np.bincount(base[changed, 0].astype(int)), [200]*4)
        np.testing.assert_array_equal(mix[changed], wide[changed])

    def test_bounds(self):
        for label in range(4):
            self.assertTrue(inside([label, 0, .29, 0, .6, .2, 1, .8]))
            self.assertFalse(inside([label, 0, .31, 0, .6, .2, 1, .8]))
            self.assertFalse(inside([label, np.pi/2, 0, .31, .6, .2, 1, .8]))
        # Arc endpoints fit, but the interior minimum crosses the top.
        self.assertFalse(inside([2, 0, 0, -.7, .6, .2, 1, .8]))
