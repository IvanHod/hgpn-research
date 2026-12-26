import unittest
from unittest.mock import patch
import numpy as np
from src.selection import validation, OrderLayer, fit, data, sample
from src.run import cfg


class SelectionTests(unittest.TestCase):
    def test_replay(self):
        layer = OrderLayer('free')
        split = dict(train=data(sample(50, 30)), val=data(sample(10, 31)))
        snapshots = []
        with patch.dict(cfg, epochs=4):
            best, r = fit(layer, 11, split, snapshots=snapshots)
            ref, _ = fit(layer, 11, split)
        self.assertEqual(len(snapshots), 4)
        losses = validation(layer, snapshots, split['val'])
        np.testing.assert_allclose(losses, np.array(r['history'])[:,2])
        for p, q, s in zip(best, ref, snapshots[np.argmin(losses)], strict=True):
            np.testing.assert_array_equal(p, q)
            np.testing.assert_array_equal(p, s)
        self.assertFalse(np.shares_memory(snapshots[0][0], snapshots[-1][0]))
