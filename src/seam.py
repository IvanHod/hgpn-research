"""Counterbalanced quartets of synthetic stroke continuations."""
import numpy as np
from .tiles import split
from .run import save


def panel(seed,n,kind='gap'):
    rng = np.random.default_rng(seed)
    u = np.arange(14)-6.5
    v = np.arange(7)[:,None]
    images = []
    for i in range(n):
        mid = rng.uniform(2.55,3.45)
        offset = rng.uniform(1.4,1.85)
        slope = rng.uniform(-.11,.11)
        tilt = 0.
        if kind=='near':
            offset = rng.uniform(.8,1.05)
        if kind=='tangent':
            offset = 0.
            tilt = rng.uniform(.23,.36)
        bend = rng.uniform(-.012,.012) if i%2 else 0.
        sigma = rng.uniform(.46,.71)
        amp = rng.uniform(.72,1.)
        lines = []
        for sign in (-1,1):
            y = mid+sign*offset+(slope+sign*tilt)*u+bend*u**2
            lines.append(amp*np.exp(-.5*((v-y)/sigma)**2))
        # SAME, DIFFERENT, DIFFERENT, SAME. Only the relation changes.
        for a,b in [(0,0),(0,1),(1,0),(1,1)]:
            z = np.zeros((14,14))
            start = 7*((i//2)%2)
            z[start:start+7] = np.column_stack((lines[a][:,:7],lines[b][:,7:]))
            images.append(z.T if (i//4)%2 else z)
    return np.stack(images),np.tile([1,0,0,1],n)


def data(base):
    return {k:panel(base+i,n,kind) for i,(k,n,kind) in enumerate([
        ('train',75,'gap'),('val',25,'gap'),('test',100,'gap'),
        ('near',100,'near'),('tangent',100,'tangent')])}


def audit(ds):
    seen = set()
    report = {}
    for name,(x,y) in ds.items():
        a = split(x).reshape(-1,4,4,49)
        # Identical multisets at every position within each quartet.
        for q in a:
            for tile in q.transpose(1,0,2):
                assert sorted(t.tobytes() for t in tile[[0,3]])==sorted(t.tobytes() for t in tile[[1,2]])
        fragments = {t.tobytes() for t in a.reshape(-1,49) if t.any()}
        assert not seen.intersection(fragments)
        seen.update(fragments)
        assert len(fragments)==len(x)
        signal = np.sin(a*7).sum((2,3))
        err = abs(signal@np.array([1,-1,-1,1])).max()
        assert err<1e-10
        report[name] = dict(fragments=len(fragments),max_additive_error=err)
    return report


if __name__=='__main__':
    save('seam_balance.json',{str(b):audit(data(b)) for b in (179011,179051)})
