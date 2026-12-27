import unittest
import numpy as np
from src.hierarchy import setup,forward,backward,channels,merge
from src.hierarchy_inference import compile_forward
from src.tiles import lift


class Individual(unittest.TestCase):
    def test_products(self):
        rng = np.random.default_rng(15)
        w = channels(rng.normal(size=(8,4)))
        np.testing.assert_allclose(w.sum(1),1)
        h = rng.normal(size=(3,4,4,49))
        j = rng.normal(size=(8,6,196))
        actual = np.einsum('bfp,fdp->bfd',merge(h,w),j)
        ref = np.einsum('bthp,fh,fdp->bfd',lift(h).reshape(3,4,4,196),w,j)
        np.testing.assert_allclose(actual,ref,atol=1e-12)

    def test_gradients(self):
        layers,p = setup(2,33)
        rng = np.random.default_rng(15)
        x,y = rng.random((8,14,14)),np.arange(8)%4
        base = forward(layers,p,x)[0]
        p.insert(4,np.zeros((8,4)))
        np.testing.assert_allclose(forward(layers,p,x)[0],base,atol=1e-12)
        p[4][:] = rng.normal(size=(8,4))
        np.testing.assert_allclose(compile_forward(layers,p)(x),forward(layers,p,x)[0],atol=1e-12)
        for i,g in enumerate(backward(layers,p,x,y)[1]):
            d = rng.normal(size=g.shape)
            def loss(t):
                v = p.copy()
                v[i] = p[i]+t*d
                z = forward(layers,v,x)[0]
                return (np.logaddexp.reduce(z,axis=1)-z[np.arange(8),y]).mean()
            self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(d*g).sum(),places=6)
