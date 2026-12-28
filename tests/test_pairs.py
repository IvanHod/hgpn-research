import unittest
import numpy as np
from src.pairs import MODES,KINDS,select,predict,rotated_scores,orbit,raster


class Pairs(unittest.TestCase):
    def test_orientations(self):
        x = np.random.default_rng(30).normal(size=(7,14,14))
        def fn(v):
            return v[:,0,:4]**3
        z = orbit(fn,x)
        for idx in MODES.values():
            scores = rotated_scores(z,idx)
            for i in range(4):
                np.testing.assert_allclose(scores[i],predict(fn,raster(x,i),idx))
        opposite = rotated_scores(z,MODES['opposite'])
        np.testing.assert_array_equal(opposite[:2],opposite[2:])
        np.testing.assert_allclose(rotated_scores(z,MODES['four'])[0],z.mean(0))

    def test_validation_only(self):
        rows = [dict(kind=k,modes=dict(adjacent=dict(validation=v,ce=0),
                                       opposite=dict(validation=.4,ce=1)))
                for k in KINDS for v in (.1,.9)]
        self.assertEqual(select(rows),dict.fromkeys(KINDS,'opposite'))
