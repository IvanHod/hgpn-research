import unittest
import numpy as np
from src.pair_factor import pairs, differences, margins
from src.bend_rank import ranked


class FactorTest(unittest.TestCase):
    def test_exchange(self):
        raw,x,y = pairs(174011,include_raw=True)
        np.testing.assert_array_equal(ranked(raw),x)
        np.testing.assert_array_equal(pairs(174011)[0],x)
        v = raw.reshape(1,128,2,-1)
        d = differences(v,y[None])
        np.testing.assert_array_equal(d[0],v[:,:,0]-v[:,:,1])
        sums = (d*y[None,None,:,None]).reshape(2,64,2,-1).sum(2)
        np.testing.assert_allclose(*sums,atol=1e-14)
        np.testing.assert_allclose(d,-differences(v[:,:,::-1],-y[None]))

    def test_blind(self):
        rng = np.random.default_rng(74)
        y = rng.choice([-1,1],(3,128))
        v = rng.normal(size=(3,128,2,8))
        m = margins(v,y)
        np.testing.assert_allclose(m,margins(v[:,:,::-1],-y))
        v[-1] = 0
        np.testing.assert_allclose(m[:,:,0],margins(v,y)[:,:,0])

    def test_reverse(self):
        from src.pair_factor import radial
        raw,x,y = pairs(174051,include_raw=True,match_raw=True)
        np.testing.assert_array_equal(ranked(raw),x)
        delta = (radial(raw[:,0])-radial(raw[:,1]))*y
        self.assertEqual((delta>0).sum(),64)
        self.assertLess(abs(delta).mean(),.002)
