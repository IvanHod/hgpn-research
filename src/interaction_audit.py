"""OPENBLAS_NUM_THREADS=1 python -m src.interaction_audit"""
import json
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import save, out, metrics


def audit(tag,expected=24,doc=None):
    if doc is None:
        doc = json.loads((out/(tag+'.json')).read_text())
    assert len(doc['runs']) == expected
    x,y = dataset(doc['splits'])[1]['base']
    rows = []
    for row in doc['runs']:
        w,o,k,s = (row[j] for j in ('width','outputs','kind','seed'))
        layers = m.setup(s,w,o,k)[0]
        p = list(map(np.asarray,row['weights']))
        z,(_,_,_,cache) = m.forward(layers,p,x)
        assert metrics(y,z.argmax(1)) == row['full']
        if not o:
            continue
        r,params,corr = cache[2],cache[4],cache[5]
        perm = np.random.default_rng(34).permutation(4*w)
        rp = r.reshape(len(x),4*w,o,6)[:,perm].reshape(r.shape)
        spatial = layers[1].spread in m.AXES
        grouped = spatial or k in ('within_set','between_set','tied_set','dual_set')
        if grouped:
            # Random reassignment changes support labels. Separately permute
            # complete groups and reorder their records, retaining membership.
            changed = m.aggregate(rp,params,spread=layers[1].spread)[0]
            u = p[2]+1.2*m.sigmoid(p[3])*changed
            pred = layers[1].features(u).reshape(len(x),-1)@p[-2]+p[-1]
            rng = np.random.default_rng(40)
            rp = np.stack([r[:,i,rng.permutation(w)] for i in rng.permutation(4)],1)
        coords = None
        if spatial:
            rp = r.reshape(len(x),4*w,o,6)[:,perm].reshape(r.shape)
            coords = m.centers(w)[perm]
        perm_params = (params[0],params[1][:,perm]) if layers[1].intrinsic else params
        err = np.abs(m.aggregate(rp,perm_params,labels=np.repeat(np.arange(4),w)[perm],coords=coords,unit=layers[1].unit,radial=layers[1].radial,spread=layers[1].spread,special=layers[1].index_special,local_mass=layers[1].local_mass,gain=p[5] if layers[1].gain_mode else None,bias=m.score_bias(layers,p,perm))[0]-corr).max()
        if grouped or layers[1].intrinsic or cache[-1].ndim==4 or k in ('mean','set','unit_set','mag_set','shared_set','spread_set','pooled_set'):
            assert err < 1e-10
        pair = np.repeat(p[0][:1],2,axis=0)
        pair[1,1] += np.pi
        f = np.zeros((1,4,w,49))
        f[0,0,:2] = layers[0].fields(pair)[0]
        np.testing.assert_allclose(f.sum(2),0,atol=1e-12)
        v = m.responses(f,layers[1].fields(p[2])[1])[0]
        keep = np.arange(4*w)<2
        pair_params = params
        if k=='template':
            # Inject opposite adapted fields at slots 0 and 1, keeping their templates.
            pair_params = (params[0],params[1][:1])
        elif layers[1].intrinsic:
            qp = np.zeros((1,4*w,6))
            qp[0,:2] = pair
            if layers[1].delta_score:
                qp = np.concatenate((qp,params[1][:1,:,6:]),axis=-1)
            pair_params = (params[0],qp)
        residual = np.linalg.norm(m.aggregate(v,pair_params,keep,unit=layers[1].unit,radial=layers[1].radial,spread=layers[1].spread,special=layers[1].index_special,local_mass=layers[1].local_mass,gain=p[5] if layers[1].gain_mode else None,bias=m.score_bias(layers,p))[0])
        if k == 'mean':
            assert residual < 1e-10
        rows.append(dict(width=w,kind=k,seed=s,perm_max=err,pair_norm=residual,
                         reverse=row['reverse'],remove=np.mean(row['removal'],0).tolist()))
        if layers[1].basis is not None:
            basis,coef,*tail = m.score_bias(layers,p)
            projection = layers[1].projection
            split = tail==['split'] or projection is not None
            if split:
                base,slope = np.split(coef,2,axis=1)
                rows[-1]['slope_rms'] = np.sqrt(np.mean((basis@slope.T)**2))
                low = basis@(base if projection=='absolute' else base-slope).T
                high = basis@(base+slope).T
                rows[-1]['preferred_changed'] = (low.argmax(0)!=high.argmax(0)).mean()
            else:
                base = coef
            rows[-1]['bias_rms'] = np.sqrt(np.mean((basis@base.T)**2))
            # Change only labels. Keep physical projections and descriptors fixed.
            alternatives = dict(disabled=None,opposite=(basis[::-1],coef,*tail),
                                unpaired=(basis[perm],coef,*tail))
            if tail:
                values = r.reshape(len(x),4*w,o,6)
                if projection:
                    gate = m.amplitude_gate(values,projection)
                    opposite = m.amplitude_gate(v[0,0,:2],projection)
                    parity = -1 if projection=='signed' else 1
                    np.testing.assert_allclose(opposite[0],parity*opposite[1],atol=1e-12)
                    rows[-1]['pair_gate_max'] = np.abs(opposite).max()
                    other = 'absolute' if projection=='signed' else 'signed'
                    alternatives['other_parity'] = (basis,coef,other)
                    rows[-1]['negative_fraction'] = (values[...,0]<0).mean()
                else:
                    gate = m.energy_gate(values)
                rows[-1].update(gate_mean=gate.mean(),gate_sd=gate.std(),
                                gate_weighted=(cache[-1]*gate).sum(1).mean())
                alternatives.update(static=(basis,base),pooled=None)
                if split:
                    alternatives['slope_only'] = (basis,np.hstack((np.zeros_like(base),slope)),*tail)
                    alternatives['swapped'] = (basis,np.hstack((base,-slope)),*tail)
            for key,b in alternatives.items():
                if key=='pooled':
                    # Hold the per-image/output mean gate fixed across inputs.
                    avg = gate.mean(1,keepdims=True)
                    offset = basis@base.T
                    scores = m.intrinsic_scores(values,params)
                    if split:
                        scores += offset+(avg if projection else 2*avg-1)*(basis@slope.T)
                    else:
                        scores += avg*offset
                    weights = np.exp(scores-scores.max(1,keepdims=True))
                    weights /= weights.sum(1,keepdims=True)
                    fixed = 4*np.einsum('bio,biod->bod',weights,values)
                else:
                    fixed = m.aggregate(r,params,bias=b)[0]
                u = p[2]+1.2*m.sigmoid(p[3])*fixed
                pred = (layers[1].features(u).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
                rows[-1][key] = metrics(y,pred)
                rows[-1][key+'_flip'] = (pred!=z.argmax(1)).mean()
        if layers[1].gain_mode:
            mass = cache[-1].reshape(len(x),4,w,o).sum(2)
            np.testing.assert_allclose(mass.sum(1),1,atol=1e-12)
            rows[-1].update(alpha=p[5].tolist(),max_mass=mass.max(1).mean())
            # Preserve coefficient dispersion while breaking its assignment to outputs.
            alternatives = dict(equal=0., global_competition=1., average=p[5].mean(),
                                nonnegative=p[5].clip(0), reversed_gain=p[5][::-1])
            if k in ('learnrole','fixedrole','learnmap','fixedmap'):
                initial = m.setup(s,w,o,k)[1][5]
                alternatives.update(initial=initial,opposite=1-initial)
                rows[-1]['group_means'] = [p[5][initial==i].mean() for i in (0,1)]
                rows[-1]['crossings'] = int(((p[5]>.5)!=initial).sum())
            for key,val in alternatives.items():
                fixed = m.aggregate(r,params,gain=np.atleast_1d(val))[0]
                u = p[2]+1.2*m.sigmoid(p[3])*fixed
                pred = (layers[1].features(u).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
                rows[-1][key] = metrics(y,pred)
                if key=='initial' and tag.startswith('roles_cross') and k.startswith('learn'):
                    # Linear classifier: each harmonic's exact separate logit change.
                    actual = p[2]+1.2*m.sigmoid(p[3])*corr
                    df = layers[1].features(u)-layers[1].features(actual)
                    delta = np.einsum('bod,odc->boc',df,p[-2].reshape(o,-1,4))
                    np.testing.assert_array_equal((z+delta.sum(1)).argmax(1),pred)
                    single = (z[:,None]+delta).argmax(2)
                    changed = (single!=z.argmax(1)[:,None]).mean(0)
                    shift = np.abs(p[5]-initial)
                    rms = np.sqrt(np.square(r).mean((0,1,2,4)))
                    rows[-1].update(abs_shift=shift.tolist(),response_rms=rms.tolist(),
                                    flip_one=changed.tolist(),
                                    errors_one=(single!=y[:,None]).sum(0).tolist(),
                                    shift_flip=np.corrcoef(shift,changed)[0,1],
                                    shift_response=np.corrcoef(shift,rms)[0,1])
                if key=='average' and p[5].size==1:
                    np.testing.assert_array_equal(pred,z.argmax(1))
        if tag.startswith('window_mass') and k in ('dualchange','windowmass'):
            # Hold trained weights fixed while switching only window competition.
            a = cache[-1]
            mass = a.reshape(len(x),4,w,o).sum(2)
            np.testing.assert_allclose(mass.sum(1),1,atol=1e-12)
            if layers[1].local_mass:
                np.testing.assert_allclose(mass,.25,atol=1e-12)
            swapped,alt = m.aggregate(r,params,local_mass=not layers[1].local_mass)
            global_a,local_a = (alt,a) if layers[1].local_mass else (a,alt)
            grouped_a = global_a.reshape(len(x),4,w,o)
            group_mass = grouped_a.sum(2)
            np.testing.assert_allclose(grouped_a/(4*group_mass[:,:,None]),
                                       local_a.reshape(grouped_a.shape),atol=1e-12)
            u = p[2]+1.2*m.sigmoid(p[3])*swapped
            pred = (layers[1].features(u).reshape(len(x),-1)@p[-2]+p[-1]).argmax(1)
            rows[-1].update(window_means=mass.mean((0,2)).tolist(),
                            max_mass=mass.max(1).mean(),mass95=np.quantile(mass.max(1),.95),
                            global_peak=group_mass.max(1).mean(),
                            swapped=metrics(y,pred),flip=(pred!=z.argmax(1)).mean())
        if tag.startswith('expand_inputs'):
            # Exact change in correction after removing i and renormalizing.
            weights = cache[-1][:100]
            values = r[:100].reshape(len(weights),4*w,o,6)
            total = corr[:100,None]
            if np.any(weights>=1):
                raise ValueError("Saturated softmax, use explicit leave-one-out")
            diff = (total-4*values)*(weights/(1-weights))[...,None]
            edge_rms = np.sqrt(np.mean(diff**2,axis=(0,3)))
            gain = 1.2*m.sigmoid(p[3])
            removal = np.sqrt(np.mean((diff*gain)**2,axis=(0,2,3)))
            np.testing.assert_allclose(removal,np.array(row['removal'])[:,0],atol=1e-10)
            rows[-1].update(edge_rms=edge_rms.tolist(),edge_min=float(edge_rms.min()),
                            edge_median=float(np.median(edge_rms)))
        if k.startswith(('mag_','shared_')):
            disabled = params.copy()
            disabled[:,6] = 0
            fixed = m.aggregate(r,disabled,unit=True,radial=True)[0]
            u = p[2]+1.2*m.sigmoid(p[3])*fixed
            logits = layers[1].features(u).reshape(len(x),-1)@p[-2]+p[-1]
            rows[-1].update(gamma=params[:,6].tolist(),
                            without_gamma=metrics(y,logits.argmax(1)))
        if grouped:
            rows[-1]['regrouped'] = metrics(y,pred.argmax(1))
        if tag.startswith(('support','joint')) and layers[1].spread:
            a = cache[-1]
            flat = r.reshape(len(x),4*w,o,6)
            mu = np.einsum('bio,biod->bod',a,flat)
            variances = [m.component_stats(r,a,mu,j)[2] for j in ('within','between','spread')]
            inside,outside,total = variances
            np.testing.assert_allclose(inside+outside,total,atol=1e-10,rtol=1e-10)
            rows[-1].update(within_fraction=inside.sum()/total.sum(),
                            decomposition_error=np.abs(inside+outside-total).max())
        if layers[1].spread:
            # Isolate dispersion by equalizing the scores for the opposite pair.
            n = 6*m.gain_count(layers[1].spread)
            equal = params.copy()
            equal[:,:-n] = 0
            pair = m.aggregate(v,equal,keep,spread=layers[1].spread)[0]
            zero = m.aggregate(0*v,equal,keep,spread=layers[1].spread)[0]
            np.testing.assert_array_equal(zero,0)
            fixed = m.aggregate(r,params[:,:-n])[0]
            u = p[2]+1.2*m.sigmoid(p[3])*fixed
            logits = layers[1].features(u).reshape(len(x),-1)@p[-2]+p[-1]
            rows[-1].update(equal_pair=float(np.linalg.norm(pair-zero)),
                            without_spread=metrics(y,logits.argmax(1)),
                            gain_rms=np.sqrt(np.mean(params[:,-n:]**2,0)).tolist())
        if tag.startswith(('focus','mag','shared','spread','support','joint','contrast','diagonal','coord','heads','paired_heads','expand','identity','template','delta','dualchange','window_mass','window_gain','roles','width64','place')):
            a = cache[-1]
            entropy = -(a*np.log(a.clip(1e-300))).sum(1)
            rows[-1].update(entropy=entropy.mean(),effective=np.exp(entropy).mean(),
                            top=a.max(1).mean(),top95=np.quantile(a.max(1),.95),
                            entropy_by_output=entropy.mean(0).tolist())
            if a.ndim==4:
                np.testing.assert_allclose(a.sum(1),1,atol=1e-12)
                shared = a.mean(-1,keepdims=True)
                fixed = 4*(shared*r.reshape(a.shape)).sum(1)
                u = p[2]+1.2*m.sigmoid(p[3])*fixed
                logits = layers[1].features(u).reshape(len(x),-1)@p[-2]+p[-1]
                rows[-1].update(mean_weights=metrics(y,logits.argmax(1)),
                               tv=.5*np.abs(a-shared).sum(1).mean(),
                               effective_by_coord=np.exp(entropy).mean((0,1)).tolist())
                np.testing.assert_array_equal(m.aggregate(0*v,params,keep,special=layers[1].index_special,local_mass=layers[1].local_mass,gain=p[5] if layers[1].gain_mode else None,bias=m.score_bias(layers,p))[0],0)
        if tag.startswith(('wide','expand','window_mass','window_gain','roles','width64','place')):
            rows[-1]['outputs'] = o
            if k == 'ordered' and tag.startswith('wide'):
                # Intervention on the very same checkpoint. No retraining.
                static = params[:,None,6:]
                fixed = m.aggregate(r,static)[0]
                u = p[2]+1.2*m.sigmoid(p[3])*fixed
                logits = layers[1].features(u).reshape(len(x),-1)@p[-2]+p[-1]
                rows[-1]['without_beta'] = metrics(y,logits.argmax(1))
    return rows


if __name__ == '__main__':
    data = {tag:audit(tag) for tag in ('direct','direct_check')}
    save('interaction_audit.json',data)
    for w in (4,8):
        for k in ('mean','set','ordered'):
            g = [r for a in data.values() for r in a if r['width']==w and r['kind']==k]
            print(w,k,max(r['perm_max'] for r in g),min(r['pair_norm'] for r in g),
                  max(r['pair_norm'] for r in g),
                  np.mean([r['reverse']+r['remove'] for r in g],0))
