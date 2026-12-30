import unittest
import numpy as np
from src import transfer as t,subspace as s


class Transfer(unittest.TestCase):
    def setUp(self):
        self.l,self.p = s.setup(77,True,False)
        self.x = np.random.default_rng(64).random((3,4,49))

    def test_no_leak(self):
        for h in range(4):
            v = np.delete(np.arange(4),h)
            y = self.x.copy()
            y[:,h] = 0
            a,b = [t.adapt(self.l,self.p,t.bank(self.l,self.p,x)[:,v],v) for x in (self.x,y)]
            for i,j in zip(a,b):
                np.testing.assert_array_equal(i,j)
            self.assertFalse(t.blind(self.l,self.p,y,h)['present'].any())

    def test_full(self):
        images = self.x.reshape(3,2,2,7,7).transpose(0,1,3,2,4).reshape(3,14,14)
        q = s.forward(self.l,self.p,images)[1][1]
        updated = t.adapt(self.l,self.p,t.bank(self.l,self.p,self.x),np.arange(4))[2]
        np.testing.assert_allclose(updated,s.restrict(self.l[1].fields(q)[0]))

    def test_center(self):
        tiles = next(x for _,name,x in t.panels(164001,2) if name=='equal')
        imgs = tiles[:,t.PERMS].reshape(-1,2,2,7,7).transpose(0,1,3,2,4).reshape(2,24,14,14)
        for coord in np.indices((14,14)):
            self.assertLess(np.ptp((imgs*coord).sum((-2,-1)),axis=1).max(),1e-10)

    def test_null(self):
        for h in range(4):
            d = t.blind(self.l,self.p,0*self.x,h)
            np.testing.assert_allclose(d['adapted_best'],.5)
            np.testing.assert_allclose(d['initial_mean'],.5)

    def test_swap_target(self):
        from src.transfer_pair import paired
        x = self.x[:2].copy()
        a = paired(self.l,self.p,x,2)
        x[:,2] = x[::-1,2].copy()
        b = paired(self.l,self.p,x,2)
        for k in a:
            np.testing.assert_allclose(a[k],-b[k],atol=1e-12)
        np.testing.assert_allclose(a['initial_mean'],0,atol=1e-12)

    def test_seams(self):
        from src.transfer_pair import paired
        img = np.zeros((2,14,14))
        img[0,6:8,6:8] = 1
        for h in range(4):
            d = paired(self.l,self.p,t.split(img),h)
            self.assertGreater(d['seam'][0],0)
