import unittest
import numpy as np
from src.center import panel,vertices,inside,SHIFTS,decode


class Center(unittest.TestCase):
    def test_geometry(self):
        g,q = panel(123)
        self.assertEqual(set(q),set(range(4)))
        for r in g.reshape(-1,len(q),8):
            self.assertTrue(all(inside(x) for x in r))
            np.testing.assert_array_equal(r[:,4:7],g[0,0,0,:,4:7])
        axis = np.stack((np.cos(q*np.pi/2),np.sin(q*np.pi/2)),axis=1)
        for j,s in enumerate(SHIFTS):
            np.testing.assert_allclose(g[:,:,j,:,2:4]-axis*s/7,0,atol=1e-14)
        d = np.min(abs(vertices(g)),axis=-1)
        for j in [0,1]:
            self.assertTrue((d[:,0,4-j]<d[:,0,j]).all())
            self.assertTrue((d[:,2,j]<d[:,2,4-j]).all())

    def test_decode(self):
        a = decode([dict(geometry=['0123']*45)])
        self.assertEqual(a.shape,(1,3,3,5,4))
        np.testing.assert_array_equal(a[0,2,1,3],[0,1,2,3])

    def test_signs(self):
        from src.center_effects import contrasts
        a = np.zeros((3,5))
        a[0,4] = a[2,0] = 1
        a[0,1] = a[2,3] = 1
        self.assertEqual(contrasts(a),dict(rotation=0,shift75=0,near75=1,shift40=0,near40=-1))
