import unittest
import numpy as np
from src.compare import forward, backward, init


class Comparison(unittest.TestCase):
    def test_gradients(self):
        rng = np.random.default_rng(122)
        x = rng.normal(size=(5,14,14))
        y = np.arange(5)%4
        for k in ('linear','mlp','mlp2','cnn'):
            p = init(k,123)
            _,grads = backward(k,p,x,y)
            for j,g in enumerate(grads):
                v = rng.normal(size=g.shape)
                def loss(e):
                    q = p.copy()
                    q[j] = p[j]+e*v
                    return backward(k,q,x,y)[0]
                num = (loss(1e-6)-loss(-1e-6))/2e-6
                self.assertAlmostEqual(num,(g*v).sum(),places=6)

    def test_pool_blocks(self):
        x = np.arange(196.).reshape(1,14,14)
        p = init('cnn',123)
        p[0][:] = 0
        p[0][4,:] = 1
        f = forward('cnn',p,x)[1][-1].reshape(3,3,8)
        for i,j in np.ndindex(3,3):
            np.testing.assert_allclose(f[i,j],x[0,1+4*i:5+4*i,1+4*j:5+4*j].mean())
