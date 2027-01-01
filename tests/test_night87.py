import unittest
import numpy as np
from src.night87 import model, forward
from src.night87_seq import sequential, objective
from src.model import loss_grad


class Night(unittest.TestCase):
    def test_gradients(self):
        rng = np.random.default_rng(42)
        x = rng.random((8,25))
        y = np.arange(8)%4
        for w in (2,4):
            layer,p = model(w,871)
            p[1][:] = rng.normal(size=p[1].shape)
            parallel = forward(layer,p,x)[1][0]
            seq = sequential(layer,p,x)[1][0]
            np.testing.assert_allclose(seq[:,0],parallel[:,0])
            self.assertGreater(abs(seq[:,1]-parallel[:,1]).max(),1e-4)
            for loss in (objective,loss_grad):
                for b,g in zip(p,loss(layer,p,x,y)[1]):
                    for ix in np.ndindex(b.shape):
                        old = b[ix]
                        b[ix] = old+1e-6
                        plus = loss(layer,p,x,y)[0]
                        b[ix] = old-1e-6
                        minus = loss(layer,p,x,y)[0]
                        b[ix] = old
                        self.assertAlmostEqual((plus-minus)/2e-6,g[ix],places=6)
