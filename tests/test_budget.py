import unittest
import numpy as np
from src import compare, budget


class Budget(unittest.TestCase):
    def test_prefix(self):
        x = np.random.default_rng(87).normal(size=(800,14,14))
        y = np.arange(800)%4
        ds = dict(train=(x,y),val=(x[:100],y[:100]))
        p = compare.init('mlp2',17)
        self.assertEqual(sum(a.size for a in p),406)
        q,r = compare.fit('mlp2',17,ds,initial=p,objective=compare.backward,
                          predict=compare.forward,shuffle_seed=17001,epochs=40)
        a,b = budget.train('mlp2',17,ds,{'base':(x,y)},np.ones(800,bool))
        self.assertEqual(a['history'],r['history'])
        self.assertEqual(a['history'],b['history'][:40])
        self.assertEqual(a['epoch'],r['epoch'])
        self.assertLessEqual(a['train_cpu_s'],b['train_cpu_s'])
        pred = compare.forward('mlp2',q,x)[0].argmax(1)
        self.assertEqual(a['full'],compare.metrics(y,pred))
