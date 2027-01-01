import unittest
import numpy as np
from src.curvature import tangent, terms, coordinates
from src.step_run import read, s


class CurvatureTest(unittest.TestCase):
    def test_second(self):
        layer = s.setup(701,True,False)[0][0]
        q = np.asarray(read('visible_geo_unit')['runs'][0]['weights'][0])
        d = np.random.default_rng(77).normal(size=(2,4,8,6))*.2
        d[0,0] = 0
        f,l,c = terms(layer,q,d)
        h = .0002
        r = (layer.fields(q+h*d)[0]+layer.fields(q-h*d)[0]-2*f)/(2*h*h)
        np.testing.assert_allclose(r,c,atol=2e-7,rtol=1e-5)
        u,_ = tangent(layer.fields(q)[1])
        np.testing.assert_allclose(np.linalg.norm(coordinates(l,u),axis=-1),
                                   np.linalg.norm(l,axis=-1),atol=1e-12)
        np.testing.assert_array_equal(c[0,0],0)

    def test_rank(self):
        j = np.ones((2,6,49))
        j[0] = 0
        u,_ = tangent(j)
        np.testing.assert_allclose((u*u).sum((1,2)),[0,1])
