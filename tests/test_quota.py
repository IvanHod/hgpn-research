import unittest
import numpy as np
from src.quota import half, reference, orbit


class Quota(unittest.TestCase):
    def test_odd_tail_and_order(self):
        rng = np.random.default_rng(32)
        x = rng.normal(size=(107,14,14))
        calls = []
        def fn(a):
            calls.append(len(a))
            return a[:,0,:4]**2
        order = rng.permutation(len(x))
        scores,mask = reference(orbit(fn,x),order)
        self.assertTrue((mask.sum(1)==53).all())
        calls.clear()
        result = np.vstack([half(fn,x[order[:100]]),half(fn,x[order[100:]])])
        self.assertEqual(calls,[100,100,50,50,7,7,3,3])
        np.testing.assert_allclose(result,scores[0,order])

    def test_ties(self):
        z = np.zeros((4,5,4))
        _,m = reference(z,np.array([2,4,1,0,3]))
        np.testing.assert_array_equal(m[0],[False,False,True,False,True])
        self.assertEqual(half(lambda a:a[:,0,:4],np.ones((1,14,14))).shape,(1,4))
