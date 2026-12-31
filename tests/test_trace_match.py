import unittest
import numpy as np
from src import trace_match as t
from src.transfer_pair import paired


class Trace(unittest.TestCase):
    def setUp(self):
        self.l,self.p = t.s.setup(77,True,False)
        self.x = np.random.default_rng(66).random((4,4,49))

    def test_full(self):
        d = t.measure(self.l,self.p,self.x)
        for h in range(4):
            ref = paired(self.l,self.p,self.x,h)
            for a,b in [('before','initial'),('after','adapted')]:
                for k,r in [('one','best'),('all','mean')]:
                    np.testing.assert_allclose(d[a+'_full_'+k][:,h],ref[b+'_'+r],atol=1e-12)

    def test_blind_swap(self):
        base = t.measure(self.l,self.p,self.x)
        b = t.bank(self.l,self.p,self.x)
        for h in range(4):
            alt = self.x.copy()
            alt[:,h] = alt[[1,0,3,2],h]
            other = t.bank(self.l,self.p,alt)
            for u,v in zip(t.prepare(self.l,self.p,b,h),t.prepare(self.l,self.p,other,h)):
                for i,j in zip(u,v):
                    np.testing.assert_array_equal(i,j)
            for k,v in t.measure(self.l,self.p,alt).items():
                if k!='supported':
                    np.testing.assert_allclose(v[:,h],-base[k][:,h],atol=1e-12)

    def test_coordinates(self):
        op = self.x[...,None]*np.eye(49)
        g = np.ones((4,4,49,1))
        for h in range(4):
            d = t.evaluate(op,g,h,np.zeros(4,dtype=int))
            ref = t.seam(self.x[:,:,t.EDGES],h)
            np.testing.assert_allclose(d['trace_all'],ref*14/(196+t.s.EPS),atol=1e-12)
            for a,b in [(0*op,g),(op,0*g)]:
                for v in t.evaluate(a,b,h,np.zeros(4,dtype=int)).values():
                    np.testing.assert_array_equal(v,0)

    def test_mass(self):
        from src.trace_mass import normalize,brightness
        x = self.x.copy()
        x[:,0] *= .2
        for shared,expected in [(True,1.),(False,.5)]:
            z = normalize(x,shared)
            np.testing.assert_allclose(brightness(z),expected)
            alt = x.copy()
            alt[:,0] *= 2
            self.assertEqual(np.array_equal(z[:,1:],normalize(alt,shared)[:,1:]),not shared)

    def test_blank(self):
        from src.trace_blank import compare
        b = t.bank(self.l,self.p,self.x)
        op = t.s.project(b,np.eye(49))[0]
        blank = t.s.project(t.bank(self.l,self.p,0*self.x[:1]),np.eye(49))[0]
        for h in range(4):
            for stage,(idx,g) in enumerate(t.prepare(self.l,self.p,b,h)):
                d = compare(op,blank,g,h)
                ref = t.evaluate(op,g,h,idx)
                np.testing.assert_allclose(d['raw_signed'],32*ref['trace_all'],atol=1e-12)
                if stage==0:
                    np.testing.assert_allclose(d['raw_signed'],d['delta_signed'],atol=1e-12)
                null = compare(np.broadcast_to(blank,op.shape),blank,g,h)
                np.testing.assert_allclose(null['delta_norm'],0,atol=1e-12)

    def test_swap_mass_only(self):
        from src.trace_swap import swap
        for h in range(4):
            y = swap(self.x,h)
            np.testing.assert_array_equal(np.delete(y,h,1),np.delete(self.x,h,1))
            np.testing.assert_allclose(y[:,h].sum(1),self.x[[1,0,3,2],h].sum(1))
            np.testing.assert_allclose(swap(y,h),self.x)
