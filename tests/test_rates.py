import unittest
import numpy as np
from src.rates import choose, activity, pair


class RateTests(unittest.TestCase):
    def test_validation_only(self):
        a = dict(epoch=1,history=[[1,1,.2],[2,1,.7]],full={'acc':.4})
        b = dict(epoch=2,history=[[1,1,.5],[2,1,.3]],full={'acc':.9})
        self.assertIs(choose([b,a]),a)

    def test_activity(self):
        p = [np.zeros((196,2)),np.array([0.,1.]),np.zeros((2,4)),np.zeros(4)]
        self.assertEqual(activity(np.ones((9,14,14)),p),[0,9])

    def test_pair(self):
        x = np.random.default_rng(3).normal(size=(200,14,14))
        y = np.arange(200)%4
        rows = list(pair('mlp2',4,dict(train=(x[:100],y[:100]),val=(x[100:],y[100:])),
                         dict(base=(x,y)),np.ones(200,bool)))
        self.assertEqual(sum(r['selected'] for r in rows),1)
        self.assertTrue(choose(rows)['selected'])
        self.assertEqual(rows[0]['active'][0],rows[1]['active'][0])
        self.assertEqual([len(r['active']) for r in rows],[81,81])
