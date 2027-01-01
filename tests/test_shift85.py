import unittest
import numpy as np
from src.shift85 import sample, raster, render, grid, setup, forward
from src.shift85_fields import match, approx, inverse
from src.shift85_heads import inputs, init, net


class Shift85(unittest.TestCase):
    def test_raster(self):
        rows = sample(30,91)
        x,a = raster(rows,(0,0))
        y,b = raster(rows,(1,0))
        np.testing.assert_allclose(x,render(rows,5,ss=10).reshape(-1,25))
        np.testing.assert_allclose(x.reshape(-1,5,5)[:,:,:4],y.reshape(-1,5,5)[:,:,1:])
        self.assertTrue((a&b).any() and (~b).any())
        np.testing.assert_allclose(x[a&b].sum(1),y[a&b].sum(1))

    def test_compensation(self):
        layer,p = setup(8,851)
        h = grid(layer).fields(p[0])[0].reshape(8,5,5)
        q = grid(layer,1,0).fields(p[0])[0].reshape(8,5,5)
        np.testing.assert_allclose(h[:,:,1:],q[:,:,:4])
        self.assertLess(match(h.reshape(1,8,25),h[::-1].reshape(1,8,25))[0,1],1e-15)

    def test_inverse(self):
        layer,p = setup(8,851)
        x = raster(sample(3,7),(0,0))[0]
        q = forward(grid(layer),p,x)[1][0]
        self.assertLess(inverse(layer,p,q,x)['shape']['rmse'],1e-8)
        a = approx(x,layer.fields(q)[0])
        self.assertTrue((a[:,0,None] <= a[:,1:]+1e-12).all())

    def test_heads(self):
        rng = np.random.default_rng(20)
        for mode in ['linear','mlp','cnn']:
            x = inputs(rng.normal(size=(8,25)),mode)
            p = init(x,mode,12)
            y = np.arange(8)%4
            def loss():
                z = net(p,x)
                return (np.logaddexp.reduce(z,1)-z[np.arange(8),y]).mean()
            for b,g in zip(p,net(p,x,y)):
                d = rng.normal(size=b.shape)*1e-7
                b += d
                plus = loss()
                b -= 2*d
                minus = loss()
                b += d
                self.assertAlmostEqual((plus-minus)/2e-7,(g*d).sum()/1e-7,places=6)
