import unittest
import numpy as np
from src.shift86_probe import seam, setup, grid, forward
from src.shift86_heads import recover
from src.shift85_heads import inputs, init


class Replication(unittest.TestCase):
    def test_near_edge(self):
        a,t = seam(11,64,False)
        b,u = seam(11,64,True)
        np.testing.assert_array_equal(t,u)
        np.testing.assert_array_equal(a[:,:,:2],b[:,:,:2])
        self.assertGreater(np.abs(a-b).max(),.5)

    def test_round_trip(self):
        layer,p = setup(16,861)
        x = seam(25,32,True)[0].reshape(-1,25)
        f = forward(grid(layer),p,x)[1][-1]
        for dtype,tol in [(np.float64,1e-10),(np.float32,1e-4)]:
            rec,n = recover(layer,p,f,dtype)
            self.assertEqual(n,0)
            np.testing.assert_allclose(rec,x,atol=tol)

    def test_budgets(self):
        for mode,k,expected in [('cnn',13,602),('mlp',20,604),('cnn',None,372)]:
            p = init(inputs(np.zeros((2,25)),mode),mode,861,k)
            self.assertEqual(sum(a.size for a in p),expected)
