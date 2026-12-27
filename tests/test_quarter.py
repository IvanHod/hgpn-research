import unittest
import numpy as np
from src.quarter import turn, raster, orbit, sample, check, render


class Quarter(unittest.TestCase):
    def test_direct(self):
        rows = sample(10,28)
        self.assertLess(check(rows,render(rows,14)),1e-10)
        np.testing.assert_array_equal(turn(rows,4)[:,2:],rows[:,2:])

    def test_pool(self):
        x = np.random.default_rng(28).normal(size=(10,14,14))
        def model(v):
            return v[:,0,:4]**2
        z = orbit(model,x)
        for k in range(4):
            np.testing.assert_allclose(orbit(model,raster(x,k)).mean(0),z.mean(0))

    def test_clockwise(self):
        x = np.arange(4).reshape(1,2,2)
        np.testing.assert_array_equal(raster(x,1),[[[2,0],[3,1]]])
