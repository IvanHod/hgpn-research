import unittest
from PIL import Image
import numpy as np
from src.night89_energy import STUDY,TESTS,variants,pairs,logits
from src.night87_audit import evaluate,views


class Energy(unittest.TestCase):
    def test_intervention(self):
        x = np.random.default_rng(50).random((5,64,2,25))
        raw,common,equal = variants(x).values()
        np.testing.assert_allclose((common**2).sum((-1,-2)),(equal**2).sum((-1,-2)))
        np.testing.assert_allclose(np.ptp((equal**2).sum(-1),axis=-1),0,atol=1e-12)
        np.testing.assert_allclose(common[...,0,:]/raw[...,0,:],common[...,1,:]/raw[...,1,:])
        self.assertTrue((equal<=raw).all())

    def test_energy_gallery(self):
        for seed,test in zip(STUDY.starts,TESTS):
            x,valid,*_ = pairs(test)
            v = variants(x)
            for s in STUDY.read('energy_gallery.json'):
                if s['seed']!=seed:
                    continue
                with Image.open(STUDY.root/s['file']) as im:
                    im.verify()
                i = s['index']
                self.assertTrue(valid[1,i])
                u = np.stack([v['common'][0,i],*v['equal'][:2,i]])
                for row in STUDY.read('parallel_0.json'):
                    if row['seed']!=seed:
                        continue
                    m = s[str(row['w'])]
                    z = logits(row,u)[0]
                    np.testing.assert_array_equal(z.argmax(-1),m['pred'])
                    for j in (1,2):
                        d = z[:,j-1,j]-np.delete(z[:,j-1],j,axis=-1).max(-1)
                        np.testing.assert_allclose(d,np.sum(m['terms'],2)[:,j-1]+np.array(m['bias'])[:,j-1])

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
