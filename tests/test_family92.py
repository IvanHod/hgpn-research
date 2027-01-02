import unittest
from PIL import Image
import numpy as np
from src.family92_axis import STUDY, views, evaluate, cases, summarize
from src.family92_common import subset


class Direction(unittest.TestCase):
    def test_saved(self):
        import test_family91
        test_family91.Families().check_saved(STUDY)

    def test_axes(self):
        for i,start in enumerate(STUDY.starts):
            ds = views(start,STUDY)
            x,mask,y = ds
            with np.load(STUDY.root/f'axis_{i}.npz') as archive:
                rows = STUDY.read(f'runs_{i}_0.json')
                for r in rows:
                    if r['mode'] not in ('ring','gabor') or r['seed']!=start:
                        continue
                    d = cases(r,ds)
                    key = f"{r['mode']}{r['w']}_0_{start}_"
                    saved = subset(archive,key)
                    for k in d:
                        np.testing.assert_array_equal(d[k],saved[k])
                    layer,p,z,q,f = evaluate(r,x)
                    base = layer.features(p[0]).ravel()@p[2]+p[3]
                    order = np.argsort(z[0],axis=1)
                    np.testing.assert_allclose(d['terms'].sum(1)+base[order[:,-1]]-base[order[:,-2]],
                                               d['margin'],atol=1e-12)
                    group = summarize(d)['line']['all']
                    ix = np.flatnonzero(mask.all(0)&(y==0)&(z[0].argmax(1)==0))
                    loss = []
                    for j in ix:
                        offset = 1+2*int(abs(np.sin(d['angle'][j]))>abs(np.cos(d['angle'][j])))
                        loss.extend(z[offset:offset+2,j].argmax(-1)!=0)
                    self.assertAlmostEqual(np.mean(loss),group['flip'][0])
                    self.assertEqual(group['n'],len(ix))

    def test_sheets(self):
        sheets = STUDY.read('directions.json')
        self.assertEqual(len(sheets),8)
        for s in sheets:
            with Image.open(STUDY.root/s['file']) as im:
                im.verify()
            i = STUDY.starts.index(s['seed'])
            with np.load(STUDY.root/f'axis_{i}.npz') as archive:
                j = s['index']
                for k in ('ring','gabor'):
                    d = subset(archive,f"{k}4_0_{s['seed']}_")
                    self.assertTrue(d['valid'][j] and d['correct'][j])
                    self.assertEqual(s['truth'],d['truth'][j])
                self.assertEqual(s['agree'],d['axis'][j]==d['raster'][j].argmax())
