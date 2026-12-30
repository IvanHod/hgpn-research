import unittest
import numpy as np
from src import interactions as m
from src.tiles import lift


class Interactions(unittest.TestCase):
    def test_products_and_legacy(self):
        x = np.random.default_rng(1).normal(size=(3,14,14))
        for mode,n in [('single',0),('mean',8)]:
            l,p = m.setup(11,4,n,mode)
            z,(_,_,_,cache) = m.forward(l,p,x)
            np.testing.assert_allclose(z,m.h.forward(*m.h.setup(len(l),11),x)[0],atol=1e-11)
            if cache:
                f,_,r = cache[:3]
                expected = lift(f)@l[1].fields(p[2])[1].reshape(48,196).T
                np.testing.assert_allclose(r.reshape(3,16,48),expected,atol=1e-12)

    def test_gradients(self):
        rng = np.random.default_rng(24)
        x,y = rng.random((4,14,14)),np.arange(4)
        for w,o,mode in [(8,0,'single'),(4,8,'mean'),(4,8,'set'),(8,8,'ordered'),(12,16,'slot'),(8,16,'set'),(8,16,'unit_set'),(8,16,'unit_ordered'),(8,16,'mag_set'),(8,16,'mag_ordered'),(8,16,'shared_ordered'),(8,16,'shared_set'),(8,16,'spread_set'),(8,16,'spread_ordered'),(8,16,'within_set'),(8,16,'between_set'),(8,16,'tied_set'),(8,16,'dual_set'),(8,16,'pooled_set'),(8,16,'signed_set'),(8,16,'unsigned_set'),(8,16,'xd_set'),(8,16,'yd_set'),(8,16,'diag_set'),(8,16,'xyd_set'),(8,16,'localcoord'),(8,16,'fullcoord')]+[(8,16,k) for k in (m.SPECIAL | m.PAIRS)]:
            l,p = m.setup(22,w,o,mode)
            if len(p)==7:
                p[4] += rng.normal(0,.1,p[4].shape)
            for i,g in enumerate(m.backward(l,p,x,y)[1]):
                v = rng.normal(size=g.shape)
                def loss(e):
                    q = p.copy()
                    q[i] = p[i]+e*v
                    return m.backward(l,q,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)

    def test_opposites(self):
        r = np.zeros((1,4,4,8,6))
        r[0,0,:2,:,0] = np.array([[1.],[-1.]])
        p = m.setup(11,4,8,'set')[1][4]
        np.testing.assert_array_equal(m.aggregate(r,None)[0],0)
        v = m.aggregate(r,p)[0]
        self.assertTrue((v[...,0]>0).all())
        np.testing.assert_allclose(v,m.aggregate(r[:,:,::-1],p)[0])

    def test_slot_equals_ordered_zero_beta(self):
        rng = np.random.default_rng(35)
        r = rng.normal(size=(3,4,12,16,6))
        b = rng.normal(size=(16,1,12))
        p = np.hstack((np.zeros((16,6)),b[:,0]))
        for mask in (None,np.arange(48)!=3):
            c,a = m.aggregate(r,b,mask)
            np.testing.assert_allclose(c,m.aggregate(r,p,mask)[0])
            np.testing.assert_array_equal(a[0],a[1])
            self.assertGreater(np.linalg.norm(c-m.aggregate(r[:,:,::-1],b,mask)[0]),1.)

    def test_unit_uses_raw_values_and_handles_zero(self):
        r = np.random.default_rng(36).normal(size=(2,4,8,16,6))
        r[:,0,0] = 0
        beta = np.zeros((16,6))
        np.testing.assert_allclose(m.aggregate(r,beta,unit=True)[0],m.aggregate(r,None)[0])
        beta[:,0] = 1.
        c,a = m.aggregate(r,beta,unit=True)
        g = m.pullback(r,beta,a,c,np.ones_like(c),unit=True)[0].reshape(r.shape)
        d = np.zeros_like(r)
        d[:,0,0,:,0] = 1.
        def f(t):
            return m.aggregate(r+t*d,beta,unit=True)[0].sum()
        np.testing.assert_allclose((f(1e-7)-f(-1e-7))/2e-7,(g*d).sum(),rtol=1e-6)

    def test_magnitude_score(self):
        r = np.zeros((1,4,8,16,6))
        r[0,0,0,:,0] = 2
        for kind in ('set','ordered'):
            l,p = m.setup(77,8,16,'mag_'+kind)
            x = np.random.default_rng(37).random((3,14,14))
            np.testing.assert_allclose(m.forward(l,p,x)[0],
                m.forward(*m.setup(77,8,16,'unit_'+kind),x)[0])
            p[4][:,0] = 0
            p[4][:,6] = 1
            c,a = m.aggregate(r,p[4],unit=True,radial=True)
            np.testing.assert_allclose(a[0,0],5/36)
            np.testing.assert_allclose(c[0,:,0],40/36)

    def test_shared_gamma_gradient(self):
        x = np.random.default_rng(38).random((4,14,14))
        y = np.arange(4)
        for kind in ('set','ordered'):
            l,p = m.setup(77,8,16,'shared_'+kind)
            h,q = m.setup(77,8,16,'mag_'+kind)
            p[5][0] = .31
            q[4][:,6] = .31
            np.testing.assert_array_equal(m.forward(l,p,x)[0],m.forward(h,q,x)[0])
            g = m.backward(l,p,x,y)[1]
            d = m.backward(h,q,x,y)[1]
            np.testing.assert_allclose(g[5][0],d[4][:,6].sum())
            np.testing.assert_allclose(g[4],np.delete(d[4],6,axis=1))

    def test_spread_cancellation(self):
        r = np.zeros((1,4,8,16,6))
        r[0,0,:2,:,0] = np.array([[1.],[-1.]])
        keep = np.arange(32)<2
        p = np.zeros((16,12))
        p[:,6] = 1
        c = m.aggregate(r,p,keep,spread=True)[0]
        np.testing.assert_allclose(c[...,0],4*(np.sqrt(1+1e-6)-1e-3))
        np.testing.assert_array_equal(m.aggregate(0*r,p,keep,spread=True)[0],0)
        np.testing.assert_array_equal(m.aggregate(r,p[:,:6],keep)[0],0)
        for kind in ('set','ordered'):
            x = np.random.default_rng(39).random((3,14,14))
            y = m.forward(*m.setup(77,8,16,kind),x)[0]
            np.testing.assert_allclose(m.forward(*m.setup(77,8,16,'spread_'+kind),x)[0],y)

    def test_support_variance(self):
        rng = np.random.default_rng(40)
        r = rng.normal(size=(3,4,8,16,6))
        beta = rng.normal(size=(16,6))
        for keep in (None,np.arange(32)<17,np.arange(32)<1):
            corr,a = m.aggregate(r,beta,keep)
            parts = [m.component_stats(r,a,corr/4,k)[2] for k in ('within','between','spread')]
            np.testing.assert_allclose(parts[0]+parts[1],parts[2],atol=1e-12)
        p = np.ones((16,12))
        p[:,:6] = 0
        for same in (True,False):
            v = np.zeros_like(r)
            v[:,0,0] = 1
            v[:,0 if same else 1,1] = -1
            mask = np.isin(np.arange(32),[0,1 if same else 9])
            for k in ('within','between'):
                c = m.aggregate(v,p,mask,spread=k)[0]
                expected = 4*(np.sqrt(1+1e-6)-.001) if (k=='within')==same else 0
                np.testing.assert_allclose(c,expected,atol=1e-12)

    def test_tied_components(self):
        x = np.random.default_rng(41).random((4,14,14))
        y = np.arange(4)
        l,p = m.setup(77,8,16,'tied_set')
        h,q = m.setup(77,8,16,'dual_set')
        p[4][:,6:] = .12
        q[4][:,6:] = .12
        np.testing.assert_allclose(m.forward(l,p,x)[0],m.forward(h,q,x)[0])
        g = m.backward(l,p,x,y)[1][4]
        d = m.backward(h,q,x,y)[1][4]
        np.testing.assert_allclose(g[:,6:],d[:,6:12]+d[:,12:])

    def test_contrast_sign_and_permutation(self):
        r = np.zeros((1,4,8,16,6))
        r[:,0,0] = -1
        r[:,1,0] = 1
        keep = np.isin(np.arange(32),[0,8])
        p = np.zeros((16,18))
        p[:,6:12] = 1
        xy = m.centers(8)
        perm = np.random.default_rng(42).permutation(32)
        for kind in ('signed','unsigned'):
            c = m.aggregate(r,p,keep,spread=kind)[0]
            reflected = m.aggregate(-r,p,keep,spread=kind)[0]
            np.testing.assert_allclose(c,2 if kind=='signed' else 4*(np.sqrt(.25+1e-6)-.001))
            np.testing.assert_allclose(reflected,-c if kind=='signed' else c)
            rp = r.reshape(1,32,16,6)[:,perm].reshape(r.shape)
            np.testing.assert_allclose(m.aggregate(rp,p,keep[perm],spread=kind,coords=xy[perm])[0],c)

    def test_checkerboard(self):
        xy = m.centers(8)
        d = m.coordinate(xy,'d')
        r = np.broadcast_to(d.reshape(1,4,8,1,1),(1,4,8,16,6))
        for mode in ('signed','xd','yd','diag','xyd'):
            p = np.ones((16,6+6*m.gain_count(mode)))
            p[:,:6] = 0
            c = m.aggregate(r,p,spread=mode)[0]
            np.testing.assert_allclose(c,0 if mode=='signed' else 1.)
            perm = np.random.default_rng(43).permutation(32)
            rp = r.reshape(1,32,16,6)[:,perm].reshape(r.shape)
            np.testing.assert_allclose(m.aggregate(rp,p,spread=mode,coords=xy[perm])[0],c)

    def test_coordinate_reductions(self):
        rng = np.random.default_rng(44)
        r = rng.normal(size=(3,4,8,16,6))
        beta = rng.normal(size=(16,6))
        keep = np.arange(32)!=7
        for p,q in [(beta,np.repeat(beta[:,None,:],6,axis=1)),
                    (beta[...,None],beta[:,:,None]*np.eye(6))]:
            c,a = m.aggregate(r,q,keep)
            np.testing.assert_allclose(c,m.aggregate(r,p,keep)[0],atol=1e-12)
            np.testing.assert_allclose(a.sum(1),1)
            np.testing.assert_array_equal(a[:,7],0)
        x = rng.random((4,14,14))
        for left,right in [('set','fullcoord'),('localcoord','diagstart')]:
            def logits(mode):
                return m.forward(*m.setup(77,8,16,mode),x)[0]
            np.testing.assert_allclose(logits(left),logits(right),atol=1e-12)

    def test_specialized_heads(self):
        rng = np.random.default_rng(45)
        x,y = rng.random((4,14,14)),np.arange(4)
        for k,j in m.SPECIAL.items():
            l,p = m.setup(77,8,16,k)
            h,q = m.setup(77,8,16,'fullcoord')
            np.testing.assert_allclose(m.forward(l,p,x)[0],m.forward(h,q,x)[0],atol=1e-12)
            p[4] += rng.normal(0,.1,p[4].shape)
            q[4] = p[4][:,(np.arange(6)==j).astype(int)]
            a,g = m.backward(l,p,x,y)
            b,d = m.backward(h,q,x,y)
            self.assertAlmostEqual(a,b,places=12)
            np.testing.assert_allclose(g[4][:,0],d[4][:,np.arange(6)!=j].sum(1),atol=1e-11)
            np.testing.assert_allclose(g[4][:,1],d[4][:,j],atol=1e-11)

    def test_pair_tying(self):
        rng = np.random.default_rng(46)
        x,y = rng.random((4,14,14)),np.arange(4)
        for k,(i,j) in m.PAIRS.items():
            l,p = m.setup(77,8,16,k)
            h,q = m.setup(77,8,16,'fullcoord')
            np.testing.assert_allclose(m.forward(l,p,x)[0],m.forward(h,q,x)[0],atol=1e-12)
            p[4] += rng.normal(0,.1,p[4].shape)
            ids = np.zeros(6,int)
            ids[i],ids[j] = 1,2
            q[4] = p[4][:,ids]
            a,g = m.backward(l,p,x,y)
            b,d = m.backward(h,q,x,y)
            self.assertAlmostEqual(a,b,places=12)
            for n in range(3):
                np.testing.assert_allclose(g[4][:,n],d[4][:,ids==n].sum(1),atol=1e-11)

    def test_expanded_outputs(self):
        rng = np.random.default_rng(47)
        x,y = rng.random((4,14,14)),np.arange(4)
        for k in ('phasehead','phasefreq','mean','set','ordered'):
            l,p = m.setup(77,8,32,k)
            np.testing.assert_array_equal(p[-2],m.setup(77,8,0,'single')[1][-2])
            cache = m.forward(l,p,x)[1][-1]
            cells = cache[2].reshape(4,32,192)
            expected = lift(cache[0])@l[1].fields(p[2])[1].reshape(192,196).T
            np.testing.assert_allclose(cells,expected,atol=1e-12)
            if len(p)==7:
                p[4] += rng.normal(0,.1,p[4].shape)
            v = [rng.normal(size=q.shape) for q in p]
            def loss(e):
                return m.backward(l,[q+e*u for q,u in zip(p,v)],x,y)[0]
            g = m.backward(l,p,x,y)[1]
            self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,
                                   sum((a*b).sum() for a,b in zip(g,v)),places=5)

    def test_intrinsic(self):
        rng = np.random.default_rng(48)
        x,y = rng.random((4,14,14)),np.arange(4)
        l,p = m.setup(77,8,32,'intrinsic')
        h,b = m.setup(77,8,32,'ordered')
        np.testing.assert_allclose(m.forward(l,p,x)[0],m.forward(h,b,x)[0],atol=1e-12)
        p[4] += rng.normal(0,.2,p[4].shape)
        for i,g in enumerate(m.backward(l,p,x,y)[1]):
            v = rng.normal(size=g.shape)
            def loss(e):
                q = p.copy()
                q[i] = p[i]+e*v
                return m.backward(l,q,x,y)[0]
            self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)
        _,(_,_,_,cache) = m.forward(l,p,x)
        r,(beta,q),corr = cache[2],cache[4],cache[5]
        idx = rng.permutation(32)
        rp = r.reshape(4,32,32,6)[:,idx].reshape(r.shape)
        np.testing.assert_allclose(m.aggregate(rp,(beta,q[:,idx]))[0],corr,atol=1e-12)
        self.assertGreater(np.linalg.norm(m.aggregate(rp,(beta,q))[0]-corr),1e-4)

    def test_descriptor_sources(self):
        rng = np.random.default_rng(49)
        x,y = rng.random((4,14,14)),np.arange(4)
        for k,ref in [('template','intrinsic'),('descriptor','mean')]:
            l,p = m.setup(77,8,32,k)
            h,b = m.setup(77,8,32,ref)
            np.testing.assert_allclose(m.forward(l,p,x)[0],m.forward(h,b,x)[0],atol=1e-12)
            p[4] += rng.normal(0,.25,p[4].shape)
            _,(_,_,_,cache) = m.forward(l,p,x)
            r,(beta,q),corr = cache[2],cache[4],cache[5]
            if k=='template':
                np.testing.assert_array_equal(q,np.tile(p[0],(4,4,1)))
            else:
                self.assertGreater(np.linalg.norm(q[0]-q[1]),1e-4)
            idx = rng.permutation(32)
            rp = r.reshape(4,32,32,6)[:,idx].reshape(r.shape)
            np.testing.assert_allclose(m.aggregate(rp,(beta,q[:,idx]))[0],corr,atol=1e-12)
            for i,g in enumerate(m.backward(l,p,x,y)[1]):
                v = rng.normal(size=g.shape)
                def loss(e):
                    t = p.copy()
                    t[i] = p[i]+e*v
                    return m.backward(l,t,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)

    def test_delta_paths(self):
        rng = np.random.default_rng(50)
        x,y = rng.random((4,14,14)),np.arange(4)
        l,p = m.setup(77,8,32,'delta')
        for ref in ('template','intrinsic'):
            h,b = m.setup(77,8,32,ref)
            for u,v in zip(p,b,strict=True):
                np.testing.assert_array_equal(u,v)
            np.testing.assert_allclose(m.forward(l,p,x)[0],m.forward(h,b,x)[0],atol=1e-12)
        p[4] += rng.normal(0,.2,p[4].shape)
        cache = m.forward(l,p,x)[1][-1]
        r,(beta,q),corr = cache[2],cache[4],cache[5]
        np.testing.assert_array_equal(q[...,6:],np.tile(p[0],(4,4,1)))
        same = np.tile(q[...,6:],2)
        np.testing.assert_array_equal(m.descriptor(same),0)
        g = m.descriptor(same,rng.normal(size=(4,32,8)))
        np.testing.assert_allclose(g[...,:6]+g[...,6:],0,atol=1e-12)
        idx = rng.permutation(32)
        rp = r.reshape(4,32,32,6)[:,idx].reshape(r.shape)
        np.testing.assert_allclose(m.aggregate(rp,(beta,q[:,idx]))[0],corr,atol=1e-12)
        for i,g in enumerate(m.backward(l,p,x,y)[1]):
            v = rng.normal(size=g.shape)
            def loss(e):
                t = p.copy()
                t[i] = p[i]+e*v
                return m.backward(l,t,x,y)[0]
            self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)

    def test_dual_coordinates(self):
        rng = np.random.default_rng(51)
        x,y = rng.random((4,14,14)),np.arange(4)
        l,p = m.setup(77,8,32,'dualchange')
        h,b = m.setup(77,8,32,'dualstate')
        for u,v in zip(p,b,strict=True):
            np.testing.assert_array_equal(u,v)
        p[4] += rng.normal(0,.2,p[4].shape)
        b[4] = m.state_weights(p[4])
        np.testing.assert_allclose(m.forward(l,p,x)[0],m.forward(h,b,x)[0],atol=1e-12)
        for layers,params in [(l,p),(h,b)]:
            cache = m.forward(layers,params,x)[1][-1]
            r,(beta,q),corr = cache[2],cache[4],cache[5]
            idx = rng.permutation(32)
            rp = r.reshape(4,32,32,6)[:,idx].reshape(r.shape)
            np.testing.assert_allclose(m.aggregate(rp,(beta,q[:,idx]))[0],corr,atol=1e-12)
            for i,g in enumerate(m.backward(layers,params,x,y)[1]):
                v = rng.normal(size=g.shape)
                def loss(e):
                    t = params.copy()
                    t[i] = params[i]+e*v
                    return m.backward(layers,t,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)
        a = m.descriptor(q[...,:6])
        base = m.descriptor(q[...,6:])
        score = np.einsum('biok,ok->bio',r.reshape(4,32,32,6),p[4][:,:6])
        score += (a-base)@p[4][:,6:14].T + base@p[4][:,14:].T
        weights = np.exp(score-score.max(1,keepdims=True))
        np.testing.assert_allclose(weights/weights.sum(1,keepdims=True),cache[-1],atol=1e-12)

    def test_64_inputs(self):
        rng = np.random.default_rng(52)
        x,y = rng.random((4,14,14)),np.arange(4)
        for k in ('dualchange','set','mean','ordered'):
            l,p = m.setup(77,16,32,k)
            narrow = m.setup(77,8,32,k)[1]
            for i in (2,3,-2,-1):
                np.testing.assert_array_equal(p[i],narrow[i])
            if len(p)==7:
                p[4] += rng.normal(0,.1,p[4].shape)
            cache = m.forward(l,p,x)[1][-1]
            fields,_,r,_,params,corr,a = cache
            expected = lift(fields)@l[1].fields(p[2])[1].reshape(192,196).T
            np.testing.assert_allclose(r.reshape(4,64,192),expected,atol=1e-12)
            self.assertEqual(a.shape,(4,64,32))
            self.assertTrue(np.all(a>0))
            np.testing.assert_allclose(a.sum(1),1,atol=1e-12)
            for j in range(64):
                changed = m.aggregate(r,params,np.arange(64)!=j)[0]
                self.assertTrue(np.all(np.linalg.norm(changed-corr,axis=(0,2))>1e-12))
            for i,g in enumerate(m.backward(l,p,x,y)[1]):
                v = rng.normal(size=g.shape)
                def loss(e):
                    t = p.copy()
                    t[i] = p[i]+e*v
                    return m.backward(l,t,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)

    def test_paired_image_intervals(self):
        from src.input_intervals import intervals
        y = np.repeat(np.arange(4),200)
        a = np.tile(np.arange(800)%2==0,(3,1))
        b = ~a
        a[1],b[1] = ~a[1],~b[1]
        a[2] = b[2]
        result = intervals(a,b,y)
        self.assertEqual(result['pp'],0)
        np.testing.assert_array_equal(result['percentile95'],[0,0])
        result = intervals(np.tile(y==1,(3,1)),np.zeros_like(a),y)
        np.testing.assert_array_equal(result['percentile95'],[25,25])

    def test_common_roles(self):
        ref = m.setup(77,8,32,'fixedmap')[1][5]
        self.assertEqual(ref.sum(),16)
        for seed in (77,88,99,111,122,133):
            _,p = m.setup(seed,8,32,'learnmap')
            _,q = m.setup(seed,8,32,'learnrole')
            np.testing.assert_array_equal(p[5],ref)
            self.assertTrue(np.any(ref!=q[5]))
            for i in range(len(p)):
                if i!=5:
                    np.testing.assert_array_equal(p[i],q[i])

    def test_window_roles(self):
        from src.interact_run import frozen_gain
        rng = np.random.default_rng(55)
        x,y = rng.random((4,14,14)),np.arange(4)
        l,p = m.setup(111,8,32,'fixedrole')
        q = m.setup(111,8,32,'learnrole')[1]
        for u,v in zip(p,q,strict=True):
            np.testing.assert_array_equal(u,v)
        np.testing.assert_array_equal(np.sort(p[5]),np.repeat([0.,1.],16))
        cache = m.forward(l,p,x)[1][-1]
        r,params,corr = cache[2],cache[4],cache[5]
        local = m.aggregate(r,params,local_mass=True)[0]
        glob = m.aggregate(r,params)[0]
        np.testing.assert_allclose(corr,np.where(p[5][:,None],glob,local),atol=1e-12)
        for mode in ('fixedrole','halfrole','learnrole','fixedmap','learnmap'):
            l,p = m.setup(111,8,32,mode)
            obj = m.backward if mode.startswith('learn') else frozen_gain
            for i,g in enumerate(obj(l,p,x,y)[1]):
                if i==5 and not mode.startswith('learn'):
                    np.testing.assert_array_equal(g,0)
                    continue
                v = rng.normal(size=g.shape)
                def loss(e):
                    t = p.copy()
                    t[i] = p[i]+e*v
                    return obj(l,t,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)

    def test_window_gain(self):
        rng = np.random.default_rng(54)
        x,y = rng.random((4,14,14)),np.arange(4)
        for w,mode in [(8,'sharedgain'),(16,'outputgain')]:
            l,p = m.setup(77,w,32,mode)
            p[4] += rng.normal(0,.12,p[4].shape)
            p[5][:] = rng.normal(.5,.6,p[5].shape)
            cache = m.forward(l,p,x)[1][-1]
            r,(beta,q),corr = cache[2],cache[4],cache[5]
            labels = np.repeat(np.arange(4),w)
            idx = rng.permutation(4*w)
            rp = r.reshape(4,4*w,32,6)[:,idx].reshape(r.shape)
            alt = m.aggregate(rp,(beta,q[:,idx]),gain=p[5],labels=labels[idx])[0]
            np.testing.assert_allclose(alt,corr,atol=1e-12)
            for alpha in (0,1):
                ref = m.aggregate(r,(beta,q),local_mass=alpha==0)
                actual = m.aggregate(r,(beta,q),gain=np.full_like(p[5],alpha))
                for u,v in zip(ref,actual):
                    np.testing.assert_allclose(u,v,atol=1e-12)
            for i,g in enumerate(m.backward(l,p,x,y)[1]):
                v = rng.normal(size=g.shape)
                def loss(e):
                    t = p.copy()
                    t[i] = p[i]+e*v
                    return m.backward(l,t,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)

    def test_window_mass(self):
        rng = np.random.default_rng(53)
        x,y = rng.random((4,14,14)),np.arange(4)
        for w in (8,16):
            l,p = m.setup(77,w,32,'windowmass')
            for u,v in zip(p,m.setup(77,w,32,'dualchange')[1],strict=True):
                np.testing.assert_array_equal(u,v)
            p[4] += rng.normal(0,.12,p[4].shape)
            cache = m.forward(l,p,x)[1][-1]
            r,(beta,q),corr,a = cache[2],cache[4],cache[5],cache[6]
            np.testing.assert_allclose(a.reshape(4,4,w,32).sum(2),.25,atol=1e-12)
            labels = np.repeat(np.arange(4),w)
            idx = rng.permutation(4*w)
            rp = r.reshape(4,4*w,32,6)[:,idx].reshape(r.shape)
            alt = m.aggregate(rp,(beta,q[:,idx]),local_mass=True,labels=labels[idx])[0]
            np.testing.assert_allclose(alt,corr,atol=1e-12)
            ref = sum(m.aggregate(r,(beta,q),labels==i)[0]/4 for i in range(4))
            np.testing.assert_allclose(corr,ref,atol=1e-12)
            for i,g in enumerate(m.backward(l,p,x,y)[1]):
                v = rng.normal(size=g.shape)
                def loss(e):
                    t = p.copy()
                    t[i] = p[i]+e*v
                    return m.backward(l,t,x,y)[0]
                self.assertAlmostEqual((loss(1e-6)-loss(-1e-6))/2e-6,(g*v).sum(),places=5)
