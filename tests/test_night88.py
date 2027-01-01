import unittest
import numpy as np
from PIL import Image
from src.night88_pairs import STUDY,SEEDS,pairs,logits
from src.night87_audit import views,evaluate


class Pairs(unittest.TestCase):
    def test_scores(self):
        for mode in ('parallel','controls','sequential'):
            for aug in (0,1):
                for r in STUDY.read(f'{mode}_{aug}.json'):
                    for s in r['scores'].values():
                        m = np.asarray(s['cm'])
                        self.assertEqual(m.sum(),s['n'])
                        self.assertAlmostEqual(m.trace()/m.sum(),s['acc'])
                        self.assertAlmostEqual((m.diagonal()/m.sum(1)).mean(),s['macro'])

    def test_contributions(self):
        for seed,test in zip(STUDY.starts,SEEDS):
            x,valid,similar,changes = pairs(test)
            for r in STUDY.read('parallel_0.json'):
                if r['seed']!=seed:
                    continue
                z,h = logits(r,x)
                for sheet in STUDY.read('pairs_gallery.json'):
                    if sheet['seed']!=seed:
                        continue
                    i = sheet['index']
                    self.assertTrue(valid[1,i] and similar[1,i])
                    with Image.open(STUDY.root/sheet['file']) as im:
                        im.verify()
                    a = sheet[str(r['w'])]
                    np.testing.assert_array_equal(z[:2,i].argmax(-1),a['pred'])
                    d = z[:2,i,:,2]-z[:2,i,:,1]
                    np.testing.assert_allclose(np.sum(a['contributions'],1),d[:,1]-d[:,0],atol=1e-12)

    def test_gallery(self):
        for seed in STUDY.starts:
            x,mask,y = views(seed,STUDY)
            for mode in ('parallel','sequential'):
                for aug in (0,1):
                    for r in STUDY.read(f'{mode}_{aug}.json'):
                        if r['seed']!=seed:
                            continue
                        a,b = [evaluate(r,x[:2],init)[2].argmax(-1) for init in (True,False)]
                        for sheet in STUDY.read('examples.json'):
                            if (sheet['seed'],sheet['mode'],sheet['aug'])!=(seed,mode,aug):
                                continue
                            ids = sheet['ids']
                            self.assertTrue(mask[1,ids].all() and (y[ids]==sheet['truth']).all())
                            np.testing.assert_array_equal(np.column_stack((a[0,ids],b[0,ids],b[1,ids])),
                                                          sheet['predictions'][str(r['w'])])
