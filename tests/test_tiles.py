import unittest
import numpy as np
from src.tiles import split,lift,encode,ring,global_fields,overlaps
from src.residual import setup
from src.model import rate


class Tiles(unittest.TestCase):
    def test_mapping(self):
        x = np.arange(196).reshape(1,14,14)
        tiles = split(x)
        np.testing.assert_array_equal(tiles[0,:,0],[0,7,98,105])
        np.testing.assert_array_equal(lift(tiles[:,:,None]).sum(1),x.reshape(1,-1))

    def test_products(self):
        layer,p = setup('parallel',11)
        images = np.random.default_rng(22).random((3,14,14))
        q,h = encode(images,(layer,p[0],rate(layer,p[1])))
        axis = (np.arange(14)+.5)/7-1
        x,y = (v.ravel() for v in np.meshgrid(axis,axis))
        f = lift(h)
        np.testing.assert_allclose(global_fields(q,x,y),f,atol=1e-13)
        np.testing.assert_allclose(f @ ring(p[0],x,y).T/49,overlaps(q,p[0],7,False),atol=1e-13)
        gram = f @ f.transpose(0,2,1)
        different = np.arange(16)[:,None]//4 != np.arange(16)//4
        self.assertFalse(gram[:,different].any())
        origin = global_fields(q,np.zeros(1),np.zeros(1))
        self.assertFalse(origin[:,:12].any())
        self.assertTrue(origin[:,12:].any())
