import unittest
import numpy as np
from src.brightness import transform, tie_average, TEMPLATE, ordinary
from src.bend_rank import ranked


class BrightnessTest(unittest.TestCase):
    def test_independent(self):
        x,_ = ordinary(175001)
        a = transform(x)
        np.testing.assert_array_equal(a['joint'],ranked(x))
        for k,v in transform(x[:2]).items():
            np.testing.assert_array_equal(v,a[k][:2])
        for k in ['mass','rank_only','joint']:
            np.testing.assert_allclose(a[k].sum((-1,-2)),TEMPLATE.sum())

    def test_ties(self):
        x = np.arange(196).reshape(14,14)
        np.testing.assert_array_equal(tie_average(x).ravel(),TEMPLATE[::-1])
        x = x//12
        np.testing.assert_allclose(tie_average(x.T),tie_average(x).T)
        self.assertEqual(len(np.unique(tie_average(x))),len(np.unique(x)))
