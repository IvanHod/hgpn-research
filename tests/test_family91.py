import unittest
import numpy as np
from src.family91 import DIMS, setup, model, forward
from src.model import loss_grad


class Families(unittest.TestCase):
    def test_derivatives(self):
        x = np.random.default_rng(5).random((8,25))
        for kind,d in DIMS.items():
            layer,p = setup(kind,2,911)
            p[0] += np.random.default_rng(11).normal(0,.3,p[0].shape)
            q = p[0]
            h,j = layer.fields(q)
            self.assertEqual(j.shape,(2,d,25))
            self.assertLessEqual(abs(h).max(),1)
            if kind in ('polar','beta'):
                np.testing.assert_array_equal(h[:,12],0)
            eps = 1e-5
            for k in range(d):
                step = eps*np.eye(d)[k]
                diff = (layer.fields(q+step)[0]-layer.fields(q-step)[0])/(2*eps)
                np.testing.assert_allclose(diff,j[:,k],atol=1e-8)
            y = np.arange(8)%4
            _,grads = loss_grad(layer,p,x,y)
            for a,g in zip(p,grads):
                delta = np.random.default_rng(14).normal(size=a.shape)
                def ce(sign):
                    params = [b+sign*eps*delta if b is a else b for b in p]
                    z = forward(layer,params,x)[0]
                    return (np.logaddexp.reduce(z,1)-z[np.arange(8),y]).mean()
                self.assertAlmostEqual((ce(1)-ce(-1))/(2*eps),(delta*g).sum(),places=6)

    def test_initial(self):
        for w in (2,4):
            layer,p = model(w,913)
            x = np.eye(25)
            a,b = setup('ring',w,913)
            np.testing.assert_array_equal(forward(layer,p,x)[0],forward(a,b,x)[0])
            for group in [('gabor','free','ellipse'),('polar','beta')]:
                fields = [l.fields(params[0])[0] for l,params in (setup(k,w,913) for k in group)]
                for h in fields[1:]:
                    np.testing.assert_allclose(fields[0],h,atol=1e-14)

    def test_saved(self):
        from src.family91 import STUDY
        self.check_saved(STUDY)

    def check_saved(self,STUDY):
        from PIL import Image
        from src.family91 import evaluate
        from src.night87_audit import views
        for i,seed in enumerate(STUDY.starts):
            x,ok,y = views(seed,STUDY)
            examples = STUDY.read(f'examples_{i}.json')
            self.assertEqual(len(examples),48)
            for a in (0,1):
                for r in STUDY.read(f'runs_{i}_{a}.json'):
                    self.assertEqual(r['params'],6*r['dim']+4)
                    for s in r['scores'].values():
                        cm = np.array(s['cm'])
                        self.assertEqual(cm.sum(),s['n'])
                        self.assertAlmostEqual(cm.trace()/cm.sum(),s['acc'])
                        self.assertAlmostEqual((cm.diagonal()/cm.sum(1)).mean(),s['macro'])
                    if r['seed']!=seed:
                        continue
                    for e in examples:
                        if e['aug']!=a or e['mode']!=r['mode']:
                            continue
                        with Image.open(STUDY.root/e['file']) as image:
                            image.verify()
                        ids = e['ids']
                        self.assertEqual(ids,examples[e['truth']]['ids'])
                        self.assertTrue(ok[1,ids].all() and (y[ids]==e['truth']).all())
                        before,after = [evaluate(r,x[:2,ids],b)[2].argmax(-1) for b in (True,False)]
                        np.testing.assert_array_equal(np.column_stack([before[0],*after]),e['predictions'][str(r['w'])])
