import unittest
import numpy as np
from src import edge_probe as e
from src.transfer_pair import paired


class EdgeTest(unittest.TestCase):
    def setUp(self):
        self.l,self.p = e.s.setup(77,True,False)
        self.x = np.random.default_rng(65).random((6,4,49))

    def test_reference(self):
        _,b = e.fields(self.l,self.p,self.x)
        a,r,_ = e.operators(b)
        for h in range(4):
            d = paired(self.l,self.p,self.x,h)
            new = e.global_scores(self.l,self.p,b.reshape(6,4,49,8),
                                  a.reshape(6,4,49,49),r.reshape(6,4,49,49),h)
            np.testing.assert_allclose(new['ridge_full'],d['adapted_best'],atol=1e-12)
            np.testing.assert_allclose(e.seam(self.x[:,:,e.EDGES],h),d['seam'])

    def test_operators(self):
        raw,b = e.fields(self.l,self.p,self.x)
        b[0] = 0
        b[1,:,0] = -b[1,:,1]
        a,r,rank = e.operators(b)
        self.assertEqual(rank[:2].tolist(),[0,7])
        np.testing.assert_allclose(a@a,a,atol=1e-12)
        for orig,new in zip((a,r),e.operators(-b[:,:,::-1])[:2]):
            np.testing.assert_allclose(orig,new,atol=1e-12)
        scaled,soft,_ = e.operators(.01*b)
        np.testing.assert_allclose(a,scaled,atol=1e-12)
        self.assertLess(np.linalg.norm(soft),np.linalg.norm(r))

    def test_edges(self):
        np.testing.assert_array_equal(self.x[:,:,e.BORDER][:,:,e.INDEX],self.x[:,:,e.EDGES])
        for h in range(4):
            np.testing.assert_array_equal(e.seam(np.zeros((6,4,4,7)),h),0)

    def test_query_locality(self):
        from src.edge_queries import queries
        baseline = dict(queries(self.l,self.p,self.x))
        for h in range(4):
            other = self.x.copy()
            other[:,h] = 0
            for k,f in queries(self.l,self.p,other):
                np.testing.assert_allclose(np.delete(f,h,1),np.delete(baseline[k],h,1))
                self.assertGreater(np.linalg.norm(f[:,h]-baseline[k][:,h]),1e-6)
