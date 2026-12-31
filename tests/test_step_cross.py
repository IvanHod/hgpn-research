import unittest
import numpy as np
from src.step_cross import s, cross, first, downstream, effects, components
from src.rank_probe import read


class StepTest(unittest.TestCase):
    def test_factorial(self):
        rng = np.random.default_rng(76)
        a,b = rng.normal(size=(2,4,4,8,6))
        a[0] = 0
        for j in [None,rng.normal(size=(8,6,49))]:
            v,ok = cross(a,b,j)
            self.assertFalse(ok[0].any())
            self.assertTrue(np.isfinite(v['L']).all())
            np.testing.assert_array_equal(v['D'][0],b[0])
            n,u = components(v['L'],j)
            np.testing.assert_allclose(n[1:],components(b,j)[0][1:])
            np.testing.assert_allclose(u[1:],components(a,j)[1][1:])
            e = effects(*v.values())
            np.testing.assert_allclose(e['total'],e['length']+e['direction'],atol=1e-12)

    def test_forward_and_derivative(self):
        layers,_ = s.setup(701,True,False)
        p = list(map(np.asarray,read('visible_geo_unit')['runs'][0]['weights']))
        x = np.random.default_rng(76).uniform(size=(4,14,14))
        x[0] = 0
        a = first(layers[0],p,x)
        h,g = downstream(layers,p,a['delta'])
        cache = s.forward(layers,p,x)[1]
        np.testing.assert_allclose(g,cache[1],atol=1e-12)
        np.testing.assert_allclose(h,(cache[3]*cache[4]).swapaxes(-1,-2),atol=1e-12)
        for i in range(6):
            v = np.eye(6)[i]*1e-6
            diff = (layers[0].fields(p[0]+v)[0]-layers[0].fields(p[0]-v)[0])/2e-6
            np.testing.assert_allclose(a['pixel']@diff.T,a['corr'][...,i],atol=1e-7)

    def test_linearization(self):
        from src.step_linear import features
        layer = s.setup(701,True,False)[0][0]
        p = list(map(np.asarray,read('visible_geo_unit')['runs'][0]['weights']))
        x = np.random.default_rng(761).uniform(size=(4,14,14))
        a = features(layer,p,x)
        np.testing.assert_allclose(a['full'],a['linear']+a['residual'],atol=1e-12)
        h = 1e-6
        central = (features(layer,p,h*x)['full']-features(layer,p,-h*x)['full'])/(2*h)
        np.testing.assert_allclose(central,a['linear'],atol=1e-7)
