import unittest
import numpy as np
from src.seam import audit,data,panel
from src.seam_run import setup,CASES,metrics
from src.dual_joint import decompose


class SeamTest(unittest.TestCase):
    def test_balance(self):
        audit(data(179011))
        _,y = panel(179011,4)
        z = np.column_stack((1-y,y))
        self.assertEqual(metrics(z,y)['quartet'],1)

    def test_gradients(self):
        x,y = panel(179001,3)
        for case in CASES[:2]:
            m,layers,p,_ = setup(case,791)
            _,grads = m.backward(layers,p,x,y)
            for a,grad in zip(p,grads):
                self.assertGreater(np.linalg.norm(grad),1e-12)
                direction = grad/np.linalg.norm(grad)
                initial = a.copy()
                loss = []
                for eps in (1e-5,-1e-5):
                    a[:] = initial+eps*direction
                    z = m.forward(layers,p,x)[0]
                    loss.append(metrics(z,y)['ce'])
                a[:] = initial
                self.assertAlmostEqual((loss[0]-loss[1])/2e-5,np.linalg.norm(grad),places=6)

    def test_additive(self):
        x,_ = panel(179001,8)
        _,layers,p,_ = setup(CASES[0],791)
        features = decompose(layers,p,x)
        for k in ['score','step']:
            def contrast(method):
                a = features[method+'_'+k].reshape(8,4,-1)
                return np.abs(a[:,0]-a[:,1]-a[:,2]+a[:,3]).max()
            self.assertLess(contrast('sum'),1e-12)
            self.assertGreater(contrast('geo'),1e-6)

    def test_halves(self):
        from src.seam_check import halves
        from src.seam_side import side
        x,y = panel(179021,24)
        a,b = halves(x)
        np.testing.assert_array_equal(a+b,x)
        self.assertFalse((a*b).any())
        np.testing.assert_array_equal(side(x)>0,y)
