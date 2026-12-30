import unittest
import numpy as np
from src import subspace as s


class Span(unittest.TestCase):
    def test_coordinates(self):
        (local,global_),p = s.setup(77,True,False)
        for axis,center in [('x',[-1,1,-1,1]),('y',[-1,-1,1,1])]:
            coord = s.restrict(getattr(global_,axis)[None])[...,0]
            ref = getattr(local,axis)[None]/2+np.array(center)[:,None]/np.sqrt(8)
            np.testing.assert_allclose(coord,ref,atol=1e-14)

    def test_degenerate(self):
        b = np.ones((4,49,8))
        g = b[:,:,:2]
        for geo in [True,False]:
            for bank,field in [(0*b,g),(b,0*g),(0*b,0*g),(b,g)]:
                score,dg,c = s.fit_score(bank,field,geo)
                db,h = s.mixed(bank,field,c,g,geo)
                for v in [score,dg,db,h]:
                    self.assertTrue(np.isfinite(v).all())
                if not bank.any() or not field.any():
                    np.testing.assert_allclose(score,0)

    def test_ce(self):
        rng = np.random.default_rng(62)
        x,y = rng.random((4,14,14)),np.arange(4)
        for geo in (True,False):
            for raw in (True,False):
                l,p = s.setup(77,geo,raw)
                for i,g in enumerate(s.backward(l,p,x,y)[1]):
                    v = rng.normal(size=g.shape)
                    def loss(e):
                        t = p.copy()
                        t[i] = p[i]+e*v
                        z = s.forward(l,t,x)[0]
                        return (np.logaddexp.reduce(z,axis=1)-z[y,y]).mean()
                    self.assertGreater(np.linalg.norm(g),1e-10)
                    self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)
