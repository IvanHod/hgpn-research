import unittest
import numpy as np
from src import residual_run as r,span_residual as a
from src.common_cut import operators,scores
from src.trace_match import prepare


class Residual(unittest.TestCase):
    def setUp(self):
        self.l,self.p = r.model('AD',77)
        self.x = np.random.default_rng(68).random((4,4,49))

    def test_planted(self):
        d = a.check(77)
        for key in ('grid_max','cut_max'):
            self.assertLess(d['known']['svd'][key],1e-11)
        self.assertEqual(d['opposite']['rank_max'],7)
        self.assertLess(d['near']['ridge']['max_gain'],1.59)

    def test_zero(self):
        ops,rank,_,_ = a.maps(np.zeros((4,49,8)))
        np.testing.assert_array_equal(rank,0)
        for m in ops:
            np.testing.assert_array_equal(m,0)

    def test_blind(self):
        b,e = r.local(self.l,self.p,self.x)
        old,op = operators(self.l,self.p,self.x)
        np.testing.assert_allclose(old,b)
        for h in range(4):
            g,t,w = r.query(self.l,self.p,b,h)
            alt = b.copy(order='K')
            alt[:,h] = 0
            for i,j in zip((g,t,w),r.query(self.l,self.p,alt,h)):
                np.testing.assert_array_equal(i,j)
            winner,fields = prepare(self.l,self.p,b,h)[1]
            np.testing.assert_array_equal(winner,w)
            np.testing.assert_allclose(fields,g)
            ref = scores(op,g,h,w)
            vals = r.compare(b,e,r.maps(b)[0][1],g,t,h,w)
            for name in ['one','all']:
                v = ref['cut_'+name]
                np.testing.assert_array_equal(vals['seam_'+name],(v>1e-12)+.5*(abs(v)<=1e-12))

    def test_decomposition(self):
        b,e = r.local(self.l,self.p,self.x)
        g,t,w = r.query(self.l,self.p,b,0)
        m,z = r.maps(b)[0]
        best,soft = b@(m@g),b@(z@g)
        np.testing.assert_allclose(r.norm2(g-soft),r.norm2(g-best)+r.norm2(best-soft),atol=1e-11)

    def test_prior(self):
        from src.residual_prior import calibrate,select
        prior = calibrate(self.l,self.p,self.x)
        b,_ = r.local(self.l,self.p,self.x)
        g = r.query(self.l,self.p,b,3)[0][:,3]
        m = r.maps(b)[0][0]
        for i,field in enumerate(g):
            err = r.norm2(field-b[:,3]@(m[:,3]@field))/r.norm2(field)
            self.assertEqual(select(prior[3],g)[i],err.mean(0).argmin())
