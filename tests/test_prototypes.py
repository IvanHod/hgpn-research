import unittest
import numpy as np
from src.prototypes import affine, means, verify


class Prototypes(unittest.TestCase):
    def test_means(self):
        y = np.array([2,1,0,3,2])
        x = np.array([3.,1.,0.,4.,7.])[:,None,None]
        np.testing.assert_array_equal(means(x,y).ravel(),[0,1,5,4])
        with self.assertRaises(ValueError):
            means(x[:3],y[:3])

    def test_scores(self):
        rng = np.random.default_rng(23)
        m = rng.normal(size=(4,196))
        x = rng.normal(size=(20,14,14))
        self.assertLess(verify(x,m,affine(m)),1e-10)

    def test_tie(self):
        m = np.array([[-1.],[1.],[3.],[4.]])
        x = np.zeros((1,1,1))
        self.assertEqual(affine(m)(x).argmax(),0)
        verify(x,m,affine(m))

    def test_unit(self):
        from src.prototype_unit import unit
        x = np.array([[[3.,4.]],[[0.,0.]]])
        np.testing.assert_allclose(unit(x),[[[.6,.8]],[[0.,0.]]])
        np.testing.assert_allclose(unit(x*2),unit(x))
