import unittest
import numpy as np
from src.level import panel,check,data,split
from src.seam_run import CASES,setup,metrics


class LevelTest(unittest.TestCase):
    def test_profile(self):
        check(data(180011))

    def test_control(self):
        x,y = panel(180091,32,'mix')
        b,z = panel(180091,32,'mix',True)
        check({'moved':(b,z)})
        np.testing.assert_array_equal(y,z)
        self.assertGreater(abs(x-b).max(),.2)
        for a,c in zip(split(x),split(b)):
            i,j = np.flatnonzero(a.any(1))
            for k in [i,j]:
                p,q = a[k].reshape(7,7),c[k].reshape(7,7)
                if j-i==2:
                    p,q = p.T,q.T
                edge = slice(-2,None) if k==i else slice(2)
                np.testing.assert_array_equal(p[:,edge],q[:,edge])
                np.testing.assert_array_equal(np.sort(p),np.sort(q))

    def test_directions(self):
        x,y = panel(180099,4,'mix')
        for case in CASES[:2]:
            m,layers,p,_ = setup(case,801)
            _,grads = m.backward(layers,p,x,y)
            for a,g in zip(p,grads):
                norm = np.linalg.norm(g)
                self.assertGreater(norm,1e-12)
                initial = a.copy()
                loss = []
                for h in (1e-5,-1e-5):
                    a[:] = initial+h*g/norm
                    loss.append(metrics(m.forward(layers,p,x)[0],y)['ce'])
                a[:] = initial
                self.assertAlmostEqual((loss[0]-loss[1])/2e-5,norm,places=6)
