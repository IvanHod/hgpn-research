import unittest
import numpy as np
from src.dual_run import features,pack,read,s,dataset


class DualTest(unittest.TestCase):
    def test_pack(self):
        x = np.random.default_rng(78).normal(size=(3,7,5))
        a = x@x.swapaxes(-1,-2)
        z = pack(a)
        np.testing.assert_allclose(z@z.T,np.einsum('bij,cij->bc',a,a))

    def test_permuted_forward(self):
        layers,_ = s.setup(701,True,False)
        p = list(map(np.asarray,read('visible_geo_unit')['runs'][0]['weights']))
        rng = np.random.default_rng(78)
        x = rng.normal(size=(6,14,14))
        x[0] = 0
        order = rng.random((6,4)).argsort(1)
        a,b,_,_ = features(layers,p,x,order)
        moved = b['pixel'].reshape(6,2,2,7,7).transpose(0,1,3,2,4).reshape(x.shape)
        check = features(layers,p,moved,order)[0]
        for k in b:
            np.testing.assert_allclose(b[k],check[k],atol=1e-10)
        np.testing.assert_allclose(a['G'],s.forward(layers,p,x)[1][1])
        np.testing.assert_allclose(b['G'],s.forward(layers,p,moved)[1][1])
        self.assertGreater(np.linalg.norm(b['score']-a['score']),.001)

    def test_balance(self):
        x,y,d,_ = dataset(178011)
        self.assertLess(abs(d).max(),.005)
        self.assertEqual(len({a.tobytes() for a in x.reshape(-1,196)}),1280)
        np.testing.assert_array_equal(y.sum(1),0)

    def test_assignment(self):
        from src.dual_joint import PERM,WEIGHT,decompose
        design = np.eye(4)[PERM].reshape(24,16)
        u,sigma,_ = np.linalg.svd(design,full_matrices=False)
        q = u[:,sigma>1e-10]
        np.testing.assert_allclose((q@q.T)[0],WEIGHT,atol=1e-14)
        layers,_ = s.setup(701,True,False)
        p = list(map(np.asarray,read('visible_geo_unit')['runs'][0]['weights']))
        x = np.random.default_rng(78).normal(size=(3,14,14))
        v = decompose(layers,p,x)
        for geo,label in [(True,'geo'),(False,'sum')]:
            layers[1].geo = geo
            cache = s.forward(layers,p,x)[1]
            np.testing.assert_allclose(v[label+'_score'],cache[8],atol=1e-12)
            np.testing.assert_allclose(v[label+'_step'],cache[1]-p[2],atol=1e-12)
