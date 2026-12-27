import unittest
import numpy as np
from src.geometry import counts,panel,inside


class Geometry(unittest.TestCase):
    def test_edges(self):
        rows = np.zeros((5,8))
        rows[:,0] = [0,1,2,3,2]
        rows[:,5] = [.25,.29,.28,.3,.29]
        rows[:,7] = [.7,.79,.8,.9,.8]
        result = counts(rows,np.array([0,2,1,3,0]))
        self.assertEqual(result.sum(),3)
        self.assertEqual(result[0,1,0,2],1)
        self.assertEqual(result[1,0,1,1],1)
        self.assertEqual(result[1,1,1,0],1)

    def test_pairs(self):
        a = panel(123)
        self.assertEqual(set(a[0,:,0]),{1,2})
        for view in a:
            np.testing.assert_array_equal(view[:,[0,1,2,3,4,6]],a[0][:,[0,1,2,3,4,6]])
            self.assertTrue(all(inside(r) for r in view))
        np.testing.assert_array_equal(a[:,0,5],[.255,.255,.325,.325])
        np.testing.assert_array_equal(a[:,0,7],[.685,.915,.685,.915])

    def test_differences(self):
        from src.geometry_effects import differences
        x = np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
        np.testing.assert_array_equal(differences(x),np.eye(2))
