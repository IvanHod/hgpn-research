import unittest
import numpy as np
from src.adaptive import choose, gated, reference, margin, orbit


class Adaptive(unittest.TestCase):
    def test_selective_calls(self):
        x = np.arange(5*16).reshape(5,4,4)/16
        calls = []
        def fn(a):
            calls.append(len(a))
            return np.column_stack([a[:,0,0],np.zeros((len(a),3))])
        z = orbit(fn,x)
        for t,n in [(0,0),(2.,2),(10.,5)]:
            calls.clear()
            result = gated(fn,x,t)
            self.assertEqual(calls,[5,5]+([n,n] if n else []))
            scores,cost = reference(z,t)
            np.testing.assert_allclose(result,scores[0])
            self.assertAlmostEqual(cost[0],2+2*n/5)

    def test_budget(self):
        rng = np.random.default_rng(31)
        z = rng.normal(size=(4,200,4))
        best,grid = choose(z,rng.integers(4,size=200))
        self.assertTrue(all(c['passes']<=3 for c in grid))
        self.assertEqual(best['ce'],min(c['ce'] for c in grid))

    def test_ties(self):
        np.testing.assert_array_equal(margin(np.array([[4,4,2,1],[3,0,4,2]])),[0,1])
