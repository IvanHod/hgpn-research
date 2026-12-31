import unittest
import numpy as np
from src.bend_rank import ranked, matched, connected
from src.rank_probe import s, controls, fit, update


class RankTest(unittest.TestCase):
    def test_histogram_and_independence(self):
        x,y = matched(172011)
        self.assertTrue(connected(x).all())
        hist = np.sort(x.reshape(-1,196))
        self.assertTrue((hist == hist[0]).all())
        np.testing.assert_array_equal(ranked(x[:1]),ranked(x)[:1])
        self.assertEqual(y.sum(),0)

    def test_scores(self):
        layers,p = s.setup(701,True,False)
        x,_ = matched(172011)
        cache = s.forward(layers,p,x[:4,0])[1]
        _,z,_,b,_,_,g,jac,_,_,inner,_ = cache
        op = s.project(b,np.eye(49))[0]
        np.testing.assert_allclose(fit(op,g),inner[3]/(inner[4]+s.EPS))
        np.testing.assert_allclose(update(b,g,jac,p),z)
        random,perm = controls(701,g)
        np.testing.assert_allclose(np.linalg.norm(random[:,:,:32],axis=1),np.linalg.norm(g,axis=1))
        np.testing.assert_allclose(update(b[:,:,perm],g[:,perm],jac[:,:,perm],p),z,atol=1e-12)
        self.assertGreater(np.linalg.norm(update(b,g[:,perm],jac[:,:,perm],p)-z),1e-4)
