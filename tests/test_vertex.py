import unittest
import numpy as np
from src.vertex import panel,vertices,inside,OFFSETS


class Vertex(unittest.TestCase):
    def test_matched(self):
        group,q = panel(123)
        self.assertEqual(set(q),set(range(4)))
        for v in group:
            np.testing.assert_array_equal(v[:,4:],group[0,:,4:])
            self.assertTrue(all(inside(r) for r in v))
        xy = vertices(group).reshape(3,3,len(q),2)
        for view in xy:
            np.testing.assert_allclose(view,xy[1],atol=1e-12)
        axis = np.stack((np.cos(q*np.pi/2),np.sin(q*np.pi/2)),axis=1)
        for offset,v in zip(OFFSETS,xy[1],strict=True):
            np.testing.assert_allclose((v*axis).sum(1)*7,offset,atol=1e-12)
        np.testing.assert_allclose(group[4,:,2:4],0,atol=1e-12)

    def test_vertex_sign(self):
        rows = np.array([[1,0,0,0,.6,.3,1,np.pi/4],[1,np.pi/2,0,0,.6,.3,1,np.pi/4]])
        np.testing.assert_allclose(vertices(rows),[[0,-.3],[.3,0]],atol=1e-12)

    def test_contrasts(self):
        from src.vertex_effects import contrasts
        a = np.array([[0.,1.,2.],[3.,0.,3.],[2.,1.,0.]])
        self.assertEqual(contrasts(a),dict(offset=3.,rotation=1.,reinforce=2.))
