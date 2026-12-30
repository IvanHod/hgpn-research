"""Individual ring+ interactions on window supports. All axes keep spatial identity."""
import numpy as np
from . import hierarchy as h
from .tiles import split
from .model import sigmoid, head_grad


def bank(seed,n):
    q = np.vstack([h.start('ring_center',seed+i*1000)[1][0]
                   for i in range((n+3)//4)])[:n]
    u = (np.arange(n)+.5)/n
    q[:,5] = np.log(u/(1-u))
    return q


AXES = {'signed':'xy','unsigned':'xy','xd':'xd','yd':'yd','xyd':'xyd','diag':'d'}


def coordinate(xy,axis):
    return 2*xy[:,0]*xy[:,1] if axis=='d' else xy[:,int(axis=='y')]


SPECIAL = {'phasehead':1,'freqhead':4,'anglehead':5}


PAIRS = {'phasefreq':(1,4),'phaseangle':(1,5),'freqangle':(4,5)}


def groups(special,d):
    ids = np.zeros(d,dtype=int)
    ids[np.atleast_1d(special)] = np.arange(1,np.size(special)+1)
    return ids


def setup(seed,width,outputs,mode):
    local = mode=='windowmass'
    common_map = mode in ('fixedmap','learnmap')
    split_roles = common_map or mode in ('fixedrole','learnrole')
    gain_mode = split_roles or mode in ('sharedgain','outputgain','halfrole')
    common = mode in ('sharedgain','halfrole')
    projection = {'signplace':'signed','signslot':'signed',
                  'absplace':'absolute','absslot':'absolute'}.get(mode)
    if projection:
        mode = 'splitslot' if mode.endswith('slot') else 'splitplace'
    split_bias = mode in ('splitplace','splitslot')
    mode = {'splitplace':'energyplace','splitslot':'energyslot'}.get(mode,mode)
    energy_bias = mode in ('energyplace','energyslot')
    mode = {'energyplace':'place','energyslot':'slotgroup'}.get(mode,mode)
    basis = None
    if mode in ('place','place_xy','slotgroup'):
        xy = 2*centers(width)
        if mode=='slotgroup':
            assert width%4==0
            xy = np.tile(2*centers(width//4),(4,1))
        basis = xy if mode=='place_xy' else np.column_stack((xy,xy.prod(1)))
    if local or gain_mode or basis is not None:
        mode = 'dualchange'
    template = mode=='template'
    descriptor_only = mode=='descriptor'
    paired = mode in ('dualchange','dualstate')
    changes = mode=='dualchange'
    delta_score = paired or mode=='delta'
    intrinsic = delta_score or mode in ('intrinsic','template','descriptor')
    if intrinsic:
        mode = 'set'
    index = SPECIAL.get(mode,PAIRS.get(mode))
    if index is not None:
        mode = 'fullcoord'
    component = mode.split('_')[0]
    if component in AXES or component in ('within','between','tied','dual','pooled'):
        mode = 'spread_'+mode.split('_',1)[1]
    spread = mode.startswith("spread_")
    mode = mode.removeprefix("spread_")
    assert not spread or mode in ("set","ordered")
    shared = mode.startswith("shared_")
    mode = mode.replace("shared_", "mag_", 1)
    radial = mode.startswith("mag_")
    mode = mode.replace("mag_", "unit_", 1)
    unit = mode.startswith("unit_")
    mode = mode.removeprefix("unit_")
    assert not unit or mode in ("set","ordered")
    assert mode in ('single','mean','set','ordered','slot','localcoord','fullcoord','diagstart') and (mode=='single')==(outputs==0)
    layers,_ = h.setup(2 if outputs else 1,seed)
    layers[-1].intrinsic = intrinsic
    layers[-1].template = template
    layers[-1].delta_score = delta_score
    layers[-1].changes = changes
    layers[-1].projection = projection
    layers[-1].split_bias = split_bias
    layers[-1].energy_bias = energy_bias
    layers[-1].basis = basis
    layers[-1].gain_mode = gain_mode
    layers[-1].local_mass = local
    layers[-1].spread = component if spread else False
    layers[-1].shared = shared
    layers[-1].index_special = index
    layers[-1].unit = unit
    layers[-1].radial = radial
    q = bank(seed,width)
    p = [q,np.zeros_like(q)]
    if outputs:
        q = bank(seed+1000,outputs)
        p.extend([q,np.zeros_like(q)])
        if mode in ('localcoord','fullcoord','diagstart'):
            # Output, target parameter, source projection (singleton for local).
            beta = np.zeros((outputs,1+np.size(index) if index is not None else 6,1 if mode=='localcoord' else 6))
            if mode=='fullcoord':
                beta[:,:,0] = .25  # reproduce shared set scores
            else:
                beta[:,0,0] = .25
            p.append(beta)
        elif mode=='slot':
            p.append(np.zeros((outputs,1,width)))
        elif mode!='mean':
            params = np.zeros((outputs,6+8*paired+8*intrinsic+6*spread*gain_count(component)+int(radial and not shared)+(width if mode=='ordered' else 0)))
            params[:,0] = .25
            if descriptor_only:
                params = np.zeros((outputs,8))
            p.append(params)
            if basis is not None:
                p.append(np.zeros((outputs,basis.shape[1]*(2 if split_bias else 1))))
            if gain_mode:
                if split_roles:
                    assert outputs%2==0
                    p.append(np.random.default_rng(56000 if common_map else seed+55000).permutation(np.tile([0.,1.],outputs//2)))
                else:
                    p.append(np.full(1 if common else outputs,.5))
            if shared:
                p.append(np.zeros(1))
    rng = np.random.default_rng(seed+3000)
    p.extend([rng.normal(0,.2,(6*(outputs or 4*width),4)),np.zeros(4)])
    return layers,p


def responses(fields,jac):
    # B x tile x channel x output x coordinate
    b,t,w,_ = fields.shape
    probes = split(jac.reshape(-1,196)).transpose(1,2,0)
    r = fields @ probes
    return r.reshape(b,t,w,*jac.shape[:2]),probes


def direction(v):
    sq = np.einsum('biod,biod->bio',v,v)
    length = np.sqrt(sq+1e-6)[...,None]
    return v/length,length,sq


def gain_count(component):
    if component in AXES:
        return len(AXES[component])
    return 2 if component in ('dual','pooled') else 1


def centers(width):
    # Tile order follows tiles.split. Unit = half an image side, y grows down.
    return np.repeat(np.array([[-.5,-.5],[.5,-.5],[-.5,.5],[.5,.5]]),width,axis=0)


def contrast(v,a,coord,unsigned):
    offset = coord[None,:,None]-np.einsum('bio,i->bo',a,coord)[:,None]
    cov = np.einsum('bio,biod->bod',a*offset,v)
    if unsigned:
        norm = np.sqrt(cov*cov+1e-6)
        return offset,cov,norm-.001,cov/norm
    return offset,cov,cov,1.


def terms(component,gains):
    if component in AXES:
        return [(axis,gains[:,6*i:6*i+6]) for i,axis in enumerate(AXES[component])]
    if component in ('dual','tied'):
        return [('within',gains[:,:6]),('between',gains[:,-6:])]
    if component=='pooled':
        return [('spread',gains[:,:6]),('rms',gains[:,6:])]
    return [(component,gains)]


def descriptor(q,grad=None):
    """Eight physical coordinates or their vector-Jacobian product."""
    if q.shape[-1]==12:
        adapted,base = np.split(q,2,axis=-1)
        if grad is None:
            return descriptor(adapted)-descriptor(base)
        return np.concatenate((descriptor(adapted,grad),descriptor(base,-grad)),axis=-1)
    a,mu,w,f,b = np.moveaxis(sigmoid(q[...,[0,2,3,4,5]]),-1,0)
    phase = q[...,1]
    angle = 2*np.pi*(b-.5)
    c,s = np.cos(phase),np.sin(phase)
    u,v = np.cos(angle),np.sin(angle)
    if grad is None:
        return np.stack((a,a*c,a*s,mu,.05+.95*w,f,u,v),axis=-1)
    g,h,i,j,k,l,m,n = np.moveaxis(grad,-1,0)
    return np.stack(((g+h*c+i*s)*a*(1-a),a*(i*c-h*s),j*mu*(1-mu),
                     .95*k*w*(1-w),l*f*(1-f),2*np.pi*(n*u-m*v)*b*(1-b)),axis=-1)


def score_descriptor(q,beta,grad=None):
    if beta.shape[1]!=22:
        return descriptor(q,grad)
    # Paired weights act on adapted and template coordinates, in that order.
    adapted,base = np.split(q,2,axis=-1)
    if grad is None:
        return np.concatenate((descriptor(adapted),descriptor(base)),axis=-1)
    return np.concatenate((descriptor(adapted,grad[...,:8]),
                           descriptor(base,grad[...,8:])),axis=-1)


def state_weights(beta):
    # B*D(q0) + C*(D(q)-D(q0)) = C*D(q) + (B-C)*D(q0).
    out = beta.copy()
    out[:,14:] -= beta[:,6:14]
    return out


def score_bias(layers,p,perm=None):
    basis = layers[1].basis
    if basis is None:
        return None
    pair = (basis if perm is None else basis[perm]),p[5]
    if layers[1].split_bias:
        return (*pair,layers[1].projection or 'split')
    return (*pair,'energy') if layers[1].energy_bias else pair


def energy_gate(v):
    sq = np.einsum('...d,...d->...',v,v)
    return sq/(1+sq)


def amplitude_gate(v,kind,derivative=False):
    inv = 1/np.sqrt(1+np.einsum('...d,...d->...',v,v))
    z = v[...,0]*inv
    gate = np.abs(z) if kind=='absolute' else z
    if not derivative:
        return gate
    grad = (-z*inv**2)[...,None]*v
    grad[...,0] += inv
    if kind=='absolute':
        grad *= np.sign(z)[...,None]  # symmetric subgradient at zero
    return gate,grad


def intrinsic_scores(v,params):
    d = v.shape[-1]
    beta,q = params
    score = score_descriptor(q,beta)@beta[:,6 if beta.shape[1]>8 else 0:].T
    if beta.shape[1]>8:
        score += np.einsum('biod,od->bio',v,beta[:,:d])
    return score


def aggregate(r,params,keep=None,unit=False,radial=False,spread=False,coords=None,special=None,local_mass=False,labels=None,gain=None,bias=None):
    b,t,w,o,d = r.shape
    v = r.reshape(b,t*w,o,d)
    if params is None:
        score = np.zeros((b,t*w,o))
    elif isinstance(params,tuple):
        score = intrinsic_scores(v,params)
        if bias is not None:
            basis,coef = bias[:2]
            if len(bias)==3 and bias[2]!='energy':
                static,slope = np.split(coef,2,axis=1)
                gate = 2*energy_gate(v)-1 if bias[2]=='split' else amplitude_gate(v,bias[2])
                score += basis@static.T+gate*(basis@slope.T)
            else:
                offset = basis@coef.T
                score += offset if len(bias)==2 else energy_gate(v)*offset
    elif special is not None:
        assert params.shape==(o,1+np.size(special),d)
        score = np.einsum('biok,ojk->bioj',v,params)
    elif params.ndim==3 and params.shape[1]==d:
        if params.shape[2]==1:
            score = v*params[:,:,0]
        else:
            score = np.einsum('biok,ojk->bioj',v,params)
    elif params.ndim==3:
        score = np.broadcast_to(np.tile(params[:,0].T,(t,1)),(b,t*w,o)).copy()
    else:
        if spread:
            n = d*gain_count(spread)
            params,gains = params[:,:-n],params[:,-n:]
        key,_,sq = direction(v) if unit else (v,None,None)
        score = np.einsum('biod,od->bio',key,params[:,:d])
        if radial:
            score += params[:,d]*np.log1p(sq)
        start = d+int(radial)
        if params.shape[1]>start:
            score += np.tile(params[:,start:].T,(t,1))
    if keep is not None:
        if not np.any(keep):
            raise ValueError('empty set')
        score[:,~keep] = -np.inf
    if local_mass or gain is not None:
        # Mask empty windows before weighting the remaining partitions.
        if labels is not None:
            order = np.argsort(labels,kind='stable')
            np.testing.assert_array_equal(labels[order],np.repeat(np.arange(t),w))
            score = score[:,order]
        grouped = score.reshape(b,t,w,o)
        peak = grouped.max(2,keepdims=True)
        weights = np.exp(grouped-np.where(np.isneginf(peak),0,peak))
        total = weights.sum(2,keepdims=True)
        if gain is None:
            weights /= t*np.maximum(total,1.)
        else:
            partition = np.log(np.maximum(total,1.))+np.where(total>0,peak,0.)
            logits = np.where(total>0,gain*partition,-np.inf)
            mass = np.exp(logits-logits.max(1,keepdims=True))
            weights *= (mass/mass.sum(1,keepdims=True))/np.maximum(total,1.)
        a = weights.reshape(b,t*w,o)
        if labels is not None:
            a = a[:,np.argsort(order)]
        return 4*np.einsum('bio,biod->bod',a,v),a
    a = np.exp(score-score.max(1,keepdims=True))
    a /= a.sum(1,keepdims=True)
    if special is not None:
        a = a[..., groups(special,d)]
    if a.ndim==4:
        return 4*(a*v).sum(1),a
    mu = np.einsum('bio,biod->bod',a,v)
    if spread:
        correction = 0
        for component,gain in terms(spread,gains):
            if component in ('x','y','d'):
                if coords is None:
                    coords = centers(w)
                coord = coordinate(coords,component)
                value = contrast(v,a,coord,spread=='unsigned')[2]
                correction = correction+gain*value
                continue
            sigma = component_stats(r,a,mu,component)[-1]
            correction = correction+gain*(sigma-1e-3)
        mu += correction
    return 4*mu,a


def dispersion(v,a,mu):
    z = v-mu[:,None]
    var = np.einsum('bio,biod->bod',a,z*z)
    return z,var,np.sqrt(var+1e-6)


def component_stats(r,a,mu,component):
    """Return direct and score derivative factors, variance and smoothed SD."""
    b,t,w,o,d = r.shape
    v = r.reshape(b,t*w,o,d)
    if component=='rms':
        second = np.einsum('bio,biod->bod',a,v*v)
        return v,v*v,second,np.sqrt(second+1e-6)
    if component not in ('within','between'):
        z,var,sigma = dispersion(v,a,mu)
        return z,z*z,var,sigma
    weights = a.reshape(b,t,w,o)
    mass = weights.sum(2)[...,None]
    local = np.einsum('btwo,btwod->btod',weights,r)
    np.divide(local,mass,out=local,where=mass>0)
    if component=='within':
        z = (r-local[:,:,None]).reshape(v.shape)
        score = z*z
        var = np.einsum('bio,biod->bod',a,score)
    else:
        delta = local-mu[:,None]
        var = (mass*delta**2).sum(1)
        z = np.broadcast_to(delta[:,:,None],r.shape).reshape(v.shape)
        # The local mean depends on the scores too.
        score = z*(2*(v-mu[:,None])-z)
    return z,score,var,np.sqrt(var+1e-6)


def pullback(r,params,a,corr,dc,unit=False,radial=False,spread=False,special=None,local_mass=False,gain=None,bias=None):
    b,t,w,o,d = r.shape
    v = r.reshape(b,t*w,o,d)
    if a.ndim==4:
        dv = 4*a*dc[:,None]
        ds = dv*(v-corr[:,None]/4)
        if special is not None:
            ids = groups(special,d)
            other = ds[...,ids==0].sum(-1,keepdims=True)
            ds = np.concatenate((other,ds[...,np.atleast_1d(special)]),axis=-1)
        if params.shape[2]==1:
            dp = (ds*v).sum((0,1))[...,None]
            dv += ds*params[:,:,0]
        else:
            dp = np.einsum('bioj,biok->ojk',ds,v)
            dv += np.einsum('bioj,ojk->biok',ds,params)
        return dv.reshape(b,t,w,o*d),[dp]
    dv = 4*a[...,None]*dc[:,None]
    extra = []
    if params is not None:
        if spread:
            n = d*gain_count(spread)
            params,gains = params[:,:-n],params[:,-n:]
            mu = np.einsum('bio,biod->bod',a,v)
            ds = 4*a*np.einsum('biod,bod->bio',v-mu[:,None],dc)
            gradients = []
            base = dv
            for component,gain in terms(spread,gains):
                if component in ('x','y','d'):
                    coord = coordinate(centers(w),component)
                    offset,cov,value,slope = contrast(v,a,coord,spread=='unsigned')
                    gradients.append((4*dc*value).sum(0))
                    factor = gain*slope
                    dv = dv+base*offset[...,None]*np.broadcast_to(factor,dc.shape)[:,None]
                    score = (v-mu[:,None])*offset[...,None]-cov[:,None]
                    ds += 4*a*np.einsum('biod,bod->bio',score,dc*factor)
                    continue
                z,score,var,sigma = component_stats(r,a,mu,component)
                gradients.append((4*dc*(sigma-1e-3)).sum(0))
                dv = dv+base*z*(gain/sigma)[:,None]
                ds += 2*a*np.einsum('biod,bod->bio',score-var[:,None],dc*gain/sigma)
            dgain = sum(gradients) if spread=='tied' else np.hstack(gradients)
        elif gain is not None:
            local = a.reshape(b,t,w,o)
            mass = local.sum(2)
            center = np.einsum('btwo,btwod->btod',local,r)/np.maximum(mass[...,None],1e-300)
            # Two paths through the within-window softmax and its log partition.
            between = np.einsum('btod,bod->bto',center-corr[:,None]/4,dc)
            within = np.einsum('btwod,bod->btwo',r-center[:,:,None],dc)
            ds = (4*local*(within+gain*between[:,:,None])).reshape(b,t*w,o)
            scores = intrinsic_scores(v,params).reshape(b,t,w,o)
            partition = np.logaddexp.reduce(scores,axis=2)
            derivative = (4*mass*partition*between).sum((0,1))
            extra.append(derivative.sum(keepdims=True) if gain.size==1 else derivative)
        elif local_mass:
            local = a.reshape(b,t,w,o)
            center = t*np.einsum('btwo,btwod->btod',local,r)
            ds = 4*local*np.einsum('btwod,bod->btwo',r-center[:,:,None],dc)
            ds = ds.reshape(b,t*w,o)
        else:
            ds = 4*a*np.einsum('biod,bod->bio',v-corr[:,None]/4,dc)
        if isinstance(params,tuple):
            beta,q = params
            if bias is not None:
                basis,coef = bias[:2]
                if len(bias)==3 and bias[2] in ('signed','absolute'):
                    gate,grad = amplitude_gate(v,bias[2],True)
                    slope = coef[:,basis.shape[1]:]
                    dv += (ds*(basis@slope.T))[...,None]*grad
                    extra.append(np.hstack((ds.sum(0).T@basis,(ds*gate).sum(0).T@basis)))
                elif len(bias)==3 and bias[2]=='split':
                    gate = energy_gate(v)
                    slope = coef[:,basis.shape[1]:]
                    dv += (4*ds*(basis@slope.T)*(1-gate)**2)[...,None]*v
                    extra.append(np.hstack((ds.sum(0).T@basis,
                                            (ds*(2*gate-1)).sum(0).T@basis)))
                elif len(bias)==3:
                    gate = energy_gate(v)
                    # d gate / d v = 2 v / (1 + ||v||^2)^2
                    dv += (2*ds*(basis@coef.T)*(1-gate)**2)[...,None]*v
                    extra.append((ds*gate).sum(0).T@basis)
                else:
                    extra.append(ds.sum(0).T@basis)
            dg = np.einsum('bio,bik->ok',ds,score_descriptor(q,beta))
            direct = score_descriptor(q,beta,ds@beta[:,6 if beta.shape[1]>8 else 0:])
            if beta.shape[1]==8:
                return dv.reshape(b,t,w,o*d),[dg,direct]
            dp = np.einsum('bio,biod->od',ds,v)
            dv += ds[...,None]*beta[:,:d]
            return dv.reshape(b,t,w,o*d),[np.hstack((dp,dg)),*extra,direct]
        if params.ndim==3:
            db = ds.reshape(b,t,w,o).sum((0,1)).T
            return dv.reshape(b,t,w,o*d),[db[:,None,:]]
        key,length,sq = direction(v) if unit else (v,None,None)
        dp = np.einsum('bio,biod->od',ds,key)
        if radial:
            dg = (ds*np.log1p(sq)).sum((0,1))
            dp = np.column_stack((dp,dg))
            dv += (2*ds*params[:,d]/(1+sq))[...,None]*v
        if params.shape[1]>d+int(radial):
            dp = np.hstack((dp,ds.reshape(b,t,w,o).sum((0,1)).T))
        beta = params[:,:d]
        if unit:
            dot = np.einsum('biod,od->bio',key,beta)
            dv += (ds[...,None]/length)*(beta-key*dot[...,None])
        else:
            dv += ds[...,None]*beta
        extra.append(np.hstack((dp,dgain)) if spread else dp)
    return dv.reshape(b,t,w,o*d),extra


def forward(layers,p,x):
    q,c = h.adapt(layers[0],p[0],p[1],split(x).reshape(-1,49))
    if len(layers)==1:
        z = q.reshape(len(x),-1,6)
        cache = None
    else:
        f,j = layers[0].fields(q)
        fields = f.reshape(len(x),4,-1,49)
        r,probes = responses(fields,layers[1].fields(p[2])[1])
        params = p[4] if len(p)==7 else None
        if layers[1].intrinsic:
            source = np.broadcast_to(p[0],q.shape) if layers[1].template else q
            if layers[1].delta_score:
                source = np.concatenate((q,np.broadcast_to(p[0],q.shape)),axis=-1)
            params = (state_weights(p[4]) if layers[1].changes else p[4],source.reshape(len(x),-1,source.shape[-1]))
        if layers[1].shared:
            # Expand a single optimizer coordinate only for pairwise evaluation.
            params = np.insert(p[4],6,p[5][0],axis=1)
        corr,a = aggregate(r,params,unit=layers[1].unit,radial=layers[1].radial,spread=layers[1].spread,special=layers[1].index_special,local_mass=layers[1].local_mass,gain=p[5] if layers[1].gain_mode else None,bias=score_bias(layers,p))
        z = p[2]+1.2*sigmoid(p[3])*corr
        cache = fields,j,r,probes,params,corr,a
    features = layers[-1].features(z).reshape(len(x),-1)
    return features@p[-2]+p[-1],(c,z,features,cache)


def backward(layers,p,x,y):
    logits,(c,z,features,cache) = forward(layers,p,x)
    loss,delta,d = head_grad(layers[-1],p[-2],logits,z,features,y)
    grads = [features.T@delta,delta.sum(0)]
    if cache is not None:
        fields,j,r,probes,params,corr,a = cache
        s = sigmoid(p[3])
        du = (d*corr).sum(0)*1.2*s*(1-s)
        dr,extra = pullback(r,params,a,corr,d*1.2*s,unit=layers[1].unit,radial=layers[1].radial,spread=layers[1].spread,special=layers[1].index_special,local_mass=layers[1].local_mass,gain=p[5] if layers[1].gain_mode else None,bias=score_bias(layers,p))
        if layers[1].shared:
            dp = extra[0]
            extra = [np.delete(dp,6,axis=1),dp[:,6].sum(keepdims=True)]
        df = dr@probes.transpose(0,2,1)
        dj = (dr.transpose(0,1,3,2)@fields).sum(0).transpose(1,0,2)
        dj = dj.reshape(-1,2,2,7,7).transpose(0,1,3,2,4).reshape(*p[2].shape,196)
        dq = d.sum(0)
        for i in range(6):
            u = p[2].astype(complex)
            u[:,i] += 1e-20j
            dq[:,i] += (dj*layers[1].fields(u)[1].imag/1e-20).sum((1,2))
        if layers[1].intrinsic:
            direct = extra.pop()
            if layers[1].changes:
                extra[0][:,6:14] -= extra[0][:,14:]
            if layers[1].delta_score:
                direct,base_grad = np.split(direct,2,axis=-1)
        grads = [dq,du]+extra+grads
        d = np.einsum('bhdk,bhk->bhd',j,df.reshape(-1,fields.shape[2],49))
        if layers[1].intrinsic and not layers[1].template:
            d += direct.reshape(d.shape)
    first,_ = h.vjp(layers[0],p[0],p[1],c,d.reshape(-1,*p[0].shape))
    if layers[-1].delta_score:
        first[0] += base_grad.reshape(-1,*p[0].shape).sum(0)
    if layers[-1].template:
        # The descriptor bypasses adaptation and shares parameters across tiles.
        first[0] += direct.reshape(-1,*p[0].shape).sum(0)
    return loss,first+grads
