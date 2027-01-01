import unittest
import numpy as np
from src.level import panel
from src.edge_decode import geometry,quantities,features,decode,s


class EdgeTest(unittest.TestCase):
    def test_geometry(self):
        x,y = panel(181001,32,'mix')
        moved,_ = panel(181001,32,'mix',True)
        _,layout,edge,mu = geometry(x)
        self.assertEqual(len(np.unique(layout)),4)
        np.testing.assert_array_equal(edge,geometry(moved)[2])
        q = quantities(mu)
        diff = abs(q[:,0,2:]-q[:,1,2:])
        np.testing.assert_array_equal(diff.sum(1)<1e-8,y)
        self.assertLess(diff.reshape(-1,4,2)[::2,:,1].max(),1e-10)
        self.assertLess(diff.reshape(-1,4,2)[1::2,:,0].max(),1e-10)

    def test_locality(self):
        x,_ = panel(181001,8,'mix')
        v,d = features(*s.setup(801,True,False),x)
        for k in ('pixel','delta','H','span','ridge'):
            np.testing.assert_allclose(v[k][::4,0],v[k][1::4,0],atol=1e-10)
        self.assertGreater(d.min(),0)
        self.assertGreater(abs(v['G'][::4,0]-v['G'][1::4,0]).max(),1e-5)

    def test_regression(self):
        rng = np.random.default_rng(81)
        x = rng.normal(size=(32,6))
        y = rng.normal(size=(32,2))
        a = decode(x,y,x)
        np.testing.assert_allclose(a,decode(3*x+1,y,3*x+1),atol=1e-10)

    def test_neighbor_variance(self):
        from src.seam81_report import decompose
        # Response on each side depends only on its neighbor.
        err = np.zeros((1,1,4,2,4))
        err[0,0,:,0,:] = np.array([-1,1,-1,1])[:,None]
        err[0,0,:,1,:] = np.array([-1,-1,1,1])[:,None]
        fixed,partner = decompose(err)
        np.testing.assert_allclose(fixed,0)
        np.testing.assert_allclose(partner,1)
        _,partner = decompose(err[...,::-1,:])
        np.testing.assert_allclose(partner,0)
