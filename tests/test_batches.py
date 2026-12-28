import unittest
import numpy as np
from src.batches import partitions, select, study


class Batches(unittest.TestCase):
    def test_group_tails(self):
        labels = np.repeat(np.arange(4),200)
        order = np.random.default_rng(33).permutation(len(labels))
        for n in (8,32,100):
            parts = partitions(order,n,labels)
            self.assertTrue(all(len(set(labels[p]))==1 and len(p)<=n for p in parts))
            np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.arange(800))
            self.assertEqual(select(order,parts).sum(),400)

    def test_ties_and_tail(self):
        parts = partitions(np.array([2,0,1,4,3]),3)
        np.testing.assert_array_equal(select(np.ones(5),parts),[0,0,1,0,1])

    def test_replay(self):
        x = np.random.default_rng(1).normal(size=(40,4,4))
        y = np.arange(40)%4
        result = study(lambda a:a[:,0,:4],x,y,y,1.,9)
        for r in result:
            self.assertAlmostEqual(np.trace(r['cm'])/40,r['acc'])
            if r['mode'] in ('random','grouped'):
                self.assertEqual(len(r['acc_by_order']),12)
                self.assertEqual(r['passes'],3)
