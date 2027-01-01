import unittest
import numpy as np
from src.local83 import kernels,jacobian,setup,curves
from src.edge_decode import decode
from src.model import forward


class Local83(unittest.TestCase):
    def test_kernel(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(40,5))
        y = rng.normal(size=(40,3))
        a,b = kernels(x[:30],y[:30],x[30:])
        np.testing.assert_allclose(a,decode(x[:30],y[:30],x[30:]),atol=1e-10)
        z = x-x[:30].mean(0)
        z /= np.sqrt((z[:30]**2).sum(1).mean())
        poly = np.column_stack((np.sqrt(2)*z,np.einsum('ni,nj->nij',z,z).reshape(40,-1)))
        np.testing.assert_allclose(b,decode(poly[:30],y[:30],poly[30:]),atol=1e-10)

    def test_jacobian(self):
        x = curves(183099,4)[0]
        layer,p = setup(16,821)
        a,j = jacobian(layer,p,x)
        direction = np.random.default_rng(83).normal(size=49)
        def fields(v):
            q = forward(layer,p,v)[1][0]
            return layer.fields(q)[0].reshape(len(v),-1)
        d = direction*1e-6
        np.testing.assert_allclose((fields(x+d)-fields(x-d))/2e-6,j@direction,atol=2e-8)

    def test_period(self):
        layer,p = setup(8,821)
        a = p[0].copy()
        a[:,1] += 2*np.pi
        np.testing.assert_allclose(layer.fields(a)[0],layer.fields(p[0])[0],atol=1e-12)
        np.testing.assert_allclose(layer.features(a),layer.features(p[0]),atol=1e-12)

    def test_shape_metric(self):
        from src.local83_metric import normalize
        x = curves(183222,32)[0]
        layer,p = setup(16,822)
        z = forward(layer,p,x)[1][2].reshape(len(x),-1,6)[:,:,2:]
        v,count = normalize(layer,p,z)
        self.assertEqual(count,0)
        np.testing.assert_allclose(v@v.T,x@x.T,atol=1e-9)
