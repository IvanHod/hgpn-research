import unittest
import numpy as np
from src.axis_probe import s, layouts, adapt, contrast
from src.rank_probe import update


class AxisTest(unittest.TestCase):
    def test_layouts(self):
        layers,p = s.setup(701,True,False)
        layer = layers[1]
        items = {k:(g,j) for k,g,j in layouts(layer,p[2])}
        f,j = layer.fields(p[2])
        for axis,dim in [('x',-1),('y',-2)]:
            def mirror(a):
                return np.flip(a.reshape(*a.shape[:-1],14,14),dim).reshape(a.shape)
            g,jac = items[axis+'_mirror']
            np.testing.assert_allclose(g,s.restrict(mirror(f)))
            np.testing.assert_allclose(jac,s.restrict(mirror(j.swapaxes(0,1))))
            for suffix in ('swap','local','mirror'):
                v = items[axis+'_'+suffix][0]
                np.testing.assert_allclose(np.sort((v*v).sum(1),axis=0),
                                           np.sort((g*g).sum(1),axis=0))
            self.assertEqual(contrast(dict.fromkeys(items,1.),axis),0.)

    def test_operator(self):
        layers,p = s.setup(702,True,False)
        b = np.random.default_rng(73).normal(size=(3,4,49,8))
        b[0] = 0
        b[1,...,1] = -b[1,...,0]
        op = s.project(b,np.eye(49))[0]
        for _,g,j in layouts(layers[1],p[2]):
            np.testing.assert_allclose(adapt(op,g,j,p),update(b,g,j,p),atol=1e-11)
            np.testing.assert_allclose(adapt(op,g,j,p)[0],p[2])
