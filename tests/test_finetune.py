import unittest
from unittest.mock import patch
import numpy as np
from src.finetune import stage, Layer, init, data, sample
from src.run import cfg


class StageTests(unittest.TestCase):
    def test_restart_uses_supplied_weights(self):
        initial = init(Layer(7,[1,2],True), 12)
        ds = dict(train=data(sample(50,301)), val=data(sample(10,302)))
        with patch.dict(cfg, epochs=3):
            _, last, _ = stage(2,initial,ds,12,17001)
            saved = [p.copy() for p in last]
            _, final, info = stage(2,last,ds,12,17002)
            _, replay, _ = stage(2,saved,ds,99,17002)
        self.assertEqual(len(info['history']),3)
        for a,b,c,d in zip(last,saved,final,replay,strict=True):
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(c,d)
            self.assertFalse(np.allclose(a,c))
