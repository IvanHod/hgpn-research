import unittest
from PIL import Image
import numpy as np
from src.night90_leader import STUDY, TESTS, panel, decompose, within
from src.night87_audit import evaluate, views


class Leader(unittest.TestCase):
    def test_within(self):
        changes = np.array([[1,0],[1,0],[0,0],[0,0]],bool)
        flips = np.array([[1,1],[1,0],[1,0],[0,0]],bool)
        r = within(changes,flips)
        self.assertEqual(r['counts'],[4,2,0,2])
        self.assertEqual(r['n_mixed'],1)
        self.assertEqual(r['within'],.5)

    def test_gallery_and_restore(self):
        sheets = STUDY.read('leader_gallery.json')
        self.assertEqual(len(sheets),8)
        for seed,test in zip(STUDY.starts,TESTS):
            ids,inputs = panel(test)
            x = inputs['fixed']
            np.testing.assert_allclose(np.ptp(np.linalg.norm(x,axis=-1),axis=(0,2)),0,atol=1e-12)
            self.assertTrue((x<=inputs['raw']).all())
            for row in STUDY.read('parallel_0.json'):
                if row['seed']!=seed:
                    continue
                z,gap,leader,restored = decompose(row,x)
                _,p,_,_,f = evaluate(row,x.reshape(5,-1,25))
                for h in range(row['w']):
                    a = f[1:].copy()
                    a[...,6*h:6*h+6] = f[0,...,6*h:6*h+6]
                    direct = (a@p[2]+p[3]).reshape(4,len(ids),2,4)
                    np.testing.assert_allclose(direct,restored[...,h,:],atol=1e-12)
                for s in sheets:
                    if s['seed']!=seed:
                        continue
                    with Image.open(STUDY.root/s['file']) as im:
                        im.verify()
                    i = ids.tolist().index(s['index'])
                    d = s['direction']
                    m = s[str(row['w'])]
                    np.testing.assert_array_equal(z[[0,d],i].argmax(-1),m['pred'])
                    np.testing.assert_array_equal(leader[[0,d],i]+1,m['leader'])
                    np.testing.assert_allclose(gap[[0,d],i],m['gap'])
                    np.testing.assert_array_equal(restored[d-1,i,:,leader[0,i]].argmax(-1),m['restored'])

    def test_cases(self):
        for seed in STUDY.starts:
            x,mask,y = views(seed,STUDY)
            for s in STUDY.read('examples.json'):
                if s['seed']!=seed:
                    continue
                ids = s['ids']
                self.assertTrue(mask[1,ids].all() and (y[ids]==s['truth']).all())
                for r in STUDY.read(f"{s['mode']}_{s['aug']}.json"):
                    if r['seed']==seed:
                        a,b = [evaluate(r,x[:2,ids],flag)[2].argmax(-1) for flag in (True,False)]
                        np.testing.assert_array_equal(np.column_stack([a[0],*b]),s['predictions'][str(r['w'])])

    def test_scores(self):
        for mode in ('parallel','controls','sequential'):
            for aug in (0,1):
                for r in STUDY.read(f'{mode}_{aug}.json'):
                    for s in r['scores'].values():
                        m = np.array(s['cm'])
                        self.assertEqual(m.sum(),s['n'])
                        self.assertAlmostEqual(m.trace()/m.sum(),s['acc'])
                        self.assertAlmostEqual((m.diagonal()/m.sum(1)).mean(),s['macro'])
