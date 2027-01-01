import unittest
import numpy as np
from src.local82_probe import setup,encode,curves,seams
from src.model import forward,loss_grad
from src.dual_run import pack


class TestLocal82(unittest.TestCase):
    def test_svd(self):
        layer,p = setup(8,821)
        x,_ = curves(182001,8)
        x[0] = 0
        r,_ = encode(layer,p,x,np.eye(49))
        np.testing.assert_allclose(r['raw'][0],p[0].ravel())
        b = r['fields'].reshape(8,8,49).transpose(0,2,1)
        b /= np.sqrt(1e-4+(b*b).sum(1,keepdims=True))
        t = b.transpose(0,2,1)
        np.testing.assert_allclose(r['ridge'],pack(b@np.linalg.solve(t@b+.1*np.eye(8),t)),atol=1e-10)
        q = np.linalg.qr(b)[0]
        np.testing.assert_allclose(r['span'],pack(q@q.transpose(0,2,1)),atol=1e-10)

    def test_targets(self):
        x,y = curves(182002,30)
        a = np.log(x.reshape(-1,7,7))
        h = .5*(a[:,2]-a[:,4])/(a[:,2]-2*a[:,3]+a[:,4])
        np.testing.assert_allclose(y[:,0],h[:,3])
        np.testing.assert_allclose(y[:,1],(h[:,4]-h[:,2])/2)
        np.testing.assert_allclose(y[:,2],(h[:,4]-2*h[:,3]+h[:,2])/(1+y[:,1]**2)**1.5)
        x,y,g,e = seams(182003,False)
        np.testing.assert_array_equal(e,seams(182003,True)[3])
        self.assertEqual(len(np.unique(x,axis=0)),len(x))

    def test_ce_gradient(self):
        for kind in ('ring_center','gabor_center','residual'):
            self.gradient(kind)

    def gradient(self,kind):
        layer,p = setup(16,821,kind)
        x,_ = curves(182004,12)
        y = np.arange(len(x))%4
        _,grad = loss_grad(layer,p,x,y)
        for a,b in zip(p,grad):
            orig = a.copy()
            loss = []
            for h in (1e-5,-1e-5):
                a[:] = orig+h*b/np.linalg.norm(b)
                z = forward(layer,p,x)[0]
                loss.append((np.logaddexp.reduce(z,1)-z[np.arange(len(y)),y]).mean())
            a[:] = orig
            self.assertAlmostEqual((loss[0]-loss[1])/2e-5,np.linalg.norm(b),places=6)
