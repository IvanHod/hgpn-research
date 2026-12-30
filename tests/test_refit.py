import unittest
import numpy as np
from src import refit,subspace as s


class Refit(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(63)
        x,y = rng.random((5,196)),np.arange(5)%4
        layers,p = s.setup(77,True,False)
        for i,g in enumerate(refit.backward(layers,p,x,y)[1]):
            self.assertGreater(np.linalg.norm(g),1e-10)
            for _ in range(2):
                v = rng.normal(size=g.shape)
                def loss(h):
                    params = p.copy()
                    params[i] = p[i]+h*v
                    z = refit.forward(layers,params,x)[0]
                    return (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
                np.testing.assert_allclose((loss(1e-6)-loss(-1e-6))/2e-6,
                                           (v*g).sum(),rtol=1e-5,atol=1e-7)

    def test_half(self):
        layers,p = s.setup(88,True,False)
        x = np.zeros((2,196))
        full = s.forward(layers,p,x)[1][1]
        _,(_,q,g,_,_,_,_,_,z,_) = refit.forward(layers,p,x)
        np.testing.assert_allclose(q,(full+p[2])/2)
        np.testing.assert_allclose(g,s.restrict(layers[1].fields(q)[0]))
        self.assertGreater(np.linalg.norm(z-full),1e-5)
