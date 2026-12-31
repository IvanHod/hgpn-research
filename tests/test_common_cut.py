import unittest
import numpy as np
from src import common_cut as c,trace_match as t
from src.trace_swap import swap


class Boundary(unittest.TestCase):
    def setUp(self):
        self.l,self.p = c.s.setup(77,True,False)
        self.x = np.random.default_rng(67).random((4,4,49))

    def test_grid(self):
        for i,layer in enumerate(self.l):
            q = self.p[2*i]
            grid = layer.fields(q)[0]
            if not i:
                np.testing.assert_allclose(c.sample(layer,q,.5),grid.T[c.EDGES],atol=1e-14)
            else:
                for h in range(4):
                    np.testing.assert_allclose(c.sample(layer,q,.5,h),
                                               c.s.restrict(grid)[h,c.EDGES],atol=1e-14)

    def test_shared(self):
        for h in range(4):
            r,k = divmod(h,2)
            for tile,edge,other in [(h^1,1-k,k),(h^2,3-r,2+r)]:
                for x,y in zip(c.coordinates(tile=h),c.coordinates(tile=tile)):
                    np.testing.assert_allclose(x[edge],y[other],atol=1e-14)

    def test_reference(self):
        d = c.measure(self.l,self.p,self.x,True)
        old = t.measure(self.l,self.p,self.x)
        for stage in ('before','after'):
            for how in ('one','all'):
                np.testing.assert_allclose(d[stage+'_center_'+how],old[stage+'_trace_'+how],atol=1e-13)
        for h in range(4):
            a = c.measure(self.l,self.p,swap(self.x,h))
            np.testing.assert_allclose(d['swap'][:,h],a['after_cut_all'][:,h],atol=1e-13)

    def test_zero(self):
        d = c.measure(self.l,self.p,0*self.x)
        for v in d.values():
            np.testing.assert_array_equal(v,0)
