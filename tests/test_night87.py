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

    def test_gallery(self):
        from src.night87 import read
        from src.night87_audit import views,evaluate
        sheets = read('examples.json')
        self.assertEqual(len(set(s['file'] for s in sheets)),32)
        for seed in (871,874):
            x,mask,y = views(seed)
            for mode in ('parallel','sequential'):
                for aug in (0,1):
                    for row in read(f'{mode}_{aug}.json'):
                        if row['seed']!=seed:
                            continue
                        pred = [evaluate(row,x[:2],init)[2].argmax(-1) for init in (True,False)]
                        for sheet in sheets:
                            if (sheet['seed'],sheet['mode'],sheet['aug'])!=(seed,mode,aug):
                                continue
                            ix = sheet['ids']
                            self.assertTrue(mask[1,ix].all())
                            self.assertTrue((y[ix]==sheet['truth']).all())
                            expected = np.column_stack((pred[0][0,ix],pred[1][0,ix],pred[1][1,ix]))
                            np.testing.assert_array_equal(expected,sheet['predictions'][str(row['w'])])

    def test_metrics(self):
        from src.night87 import read
        for mode in ('controls','parallel','sequential'):
            for aug in (0,1):
                for row in read(f'{mode}_{aug}.json'):
                    for m in row['scores'].values():
                        cm = np.asarray(m['cm'])
                        self.assertEqual(cm.sum(),m['n'])
                        self.assertAlmostEqual(cm.trace()/cm.sum(),m['acc'])
                        self.assertAlmostEqual((cm.diagonal()/cm.sum(1)).mean(),m['macro'])
                        self.assertLessEqual(m['lost']+m['gained'],m['flip']+1e-10)
