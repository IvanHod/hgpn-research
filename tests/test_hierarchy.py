import unittest
import numpy as np
from src.hierarchy import setup,forward,backward,merge
from src.tiles import lift,encode,split
from src.model import sigmoid


class HierarchyTests(unittest.TestCase):
    def test_raster(self):
        x = np.random.default_rng(1).random((5,14,14))
        layers,p = setup(2,11)
        _,h = encode(x,(layers[0],p[0],1.2*sigmoid(p[1])))
        raster = lift(h)
        np.testing.assert_allclose(merge(h),raster.sum(1)/4)
        j = layers[1].fields(p[2])[1].reshape(48,196)
        dense = raster @ j.T
        sparse = np.einsum('bthp,dtp->bthd',h,split(j)).reshape(5,16,48)
        np.testing.assert_allclose(dense,sparse,atol=1e-12)
        z = forward(layers,p,x)[1][0]
        np.testing.assert_allclose(z,p[2]+.6*dense.sum(1).reshape(5,8,6)/4,atol=1e-12)

    def test_all_gradients(self):
        rng = np.random.default_rng(21)
        x,y = rng.random((8,14,14)),np.arange(8)%4
        for depth in (1,2):
            layers,p = setup(depth,22)
            for i,g in enumerate(backward(layers,p,x,y)[1]):
                d = rng.normal(size=g.shape)
                def loss(t):
                    v = p.copy()
                    v[i] = p[i]+t*d
                    z = forward(layers,v,x)[0]
                    return (np.logaddexp.reduce(z,axis=1)-z[np.arange(8),y]).mean()
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(d*g).sum(),places=6)
