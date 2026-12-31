import unittest
import numpy as np
from src.bend import geometry, dataset, equal_mass, probe, hit


class BendTest(unittest.TestCase):
    def test_landmarks(self):
        rows = geometry(64, 171001)
        for i, group in enumerate(rows):
            corner, arc = group.transpose(1, 0, 2)
            np.testing.assert_array_equal(corner[:, 1:7], arc[:, 1:7])
            h = arc[:, 4]*(.65+.3*arc[:, 7])
            np.testing.assert_allclose(corner[:, 4]/np.tan(corner[:, 7]), h)
            t = arc[:, 1]
            v = arc[:, 2:4]+np.stack([np.sin(t), -np.cos(t)],1)*h[:, None]/2
            if i:
                np.testing.assert_allclose(abs(v).min(1), 0, atol=1e-14)
            else:
                self.assertTrue((abs(v).min(1) >= .14).all())

    def test_order(self):
        x, y = dataset(64, 171001)
        np.testing.assert_allclose(equal_mass(x).sum((-1,-2)), 16)
        self.assertEqual(y.sum(), 0)
        a = (x[0,:,0]-x[0,:,1]).reshape(len(y), -1)
        b = (x[1,:,0]-x[1,:,1]).reshape(len(y), -1)
        s = probe(a, y, b)
        np.testing.assert_allclose(s, -probe(-a, -y, -b))
        np.testing.assert_array_equal(hit(s, y), hit(-s, -y))

    def test_area(self):
        from src.bend import fixed_area
        x, _ = dataset(64, 171001)
        z = fixed_area(x, 12)
        np.testing.assert_array_equal(z.sum((-1,-2)), 16)
        self.assertTrue((z <= (x > 0)).all())
        np.testing.assert_array_equal(z, fixed_area(x, 12))
