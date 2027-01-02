import unittest
import numpy as np
from PIL import Image
from src.family93_stroke import STUDY, raster, rms, DIST, diagnose


class Stroke(unittest.TestCase):
    def test_saved(self):
        import test_family91
        test_family91.Families().check_saved(STUDY)

    def test_matching(self):
        for i in range(2):
            with np.load(STUDY.root/f'stroke_{i}.npz') as d:
                x,rows = d['x'],d['rows']
                np.testing.assert_allclose(rms(x-x[0]),d['rms'])
                np.testing.assert_array_equal(d['valid'],d['visible'] &
                    (np.abs(d['rms'][5:]-d['rms'][1:3])<=.01).all(0))
                ix = np.flatnonzero(d['valid'])[::25]
                t = rows[ix,1]
                tangent = np.column_stack((np.cos(t),np.sin(t)))
                normal = np.column_stack((-np.sin(t),np.cos(t)))
                for j,sign in enumerate((1,-1)):
                    a,ok = raster(rows[ix],sign*.5*tangent)
                    self.assertTrue(ok.all())
                    np.testing.assert_array_equal(a,x[1+j,ix])
                    b,valid = map(np.stack,zip(*(raster(rows[ix],sign*r*normal) for r in DIST)))
                    diff = abs(rms(b-x[0,ix])-rms(a-x[0,ix]))
                    pick = np.where(valid,diff,np.inf).argmin(0)
                    np.testing.assert_array_equal(DIST[pick],d['length'][j,ix])
                    np.testing.assert_array_equal(b[pick,np.arange(len(ix))],x[5+j,ix])
                    np.testing.assert_array_equal(b[-1],x[3+j,ix])

    def test_predictions_and_contrasts(self):
        selected = STUDY.read('selected.json')
        self.assertEqual(len(selected),8)
        for i,start in enumerate(STUDY.starts):
            with np.load(STUDY.root/f'stroke_{i}.npz') as d:
                scores = {r['key']:r['groups'] for r in STUDY.read(f'stroke_{i}.json')}
                for r in STUDY.read(f'runs_{i}_0.json'):
                    if r['mode'] not in ('ring','gabor') or r['w']!=4:
                        continue
                    key = f"{r['mode']}4_0_{r['seed']}"
                    pred = diagnose(r,d['x'])['pred']
                    np.testing.assert_array_equal(pred,d[key+'_pred'])
                    ok = d['valid'].copy()
                    for k in ('ring','gabor'):
                        ok &= d[f"{k}4_0_{r['seed']}_pred"][0]==0
                    for j in range(3):
                        loss = np.mean(pred[1+2*j:3+2*j,ok]!=0)
                        self.assertAlmostEqual(loss,scores[key]['shared']['error'][j])
                    for s in selected:
                        if s['seed']==r['seed']:
                            with Image.open(STUDY.root/s['file']) as im:
                                im.verify()
                            self.assertTrue(ok[s['index']])
                            self.assertEqual(s[r['mode']],bool(pred[5:,s['index']].any()))
