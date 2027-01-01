"""CPU first layer, shared primitives and shifts for every width."""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .carriers import Carrier
from .interactions import bank
from .model import forward
from .run import fit,metrics,save
from .shapes import sample,render

BASES = (182011,182051)
STAGES = dict(start=(4,8),wide=(16,24,32),gabor=(32,),residual=(32,))


def setup(w,seed,kind='ring_center'):
    layer = Carrier('ring_center' if kind=='residual' else kind)
    layer.local_error = kind=='residual'
    layer.bounded = True
    q = bank(seed,w)
    weights = np.random.default_rng(seed+3000).normal(0,.2*np.sqrt(8/w),(6*w,4))
    return layer,[q,np.zeros_like(q),weights,np.zeros(4)]


def images(base):
    ds = {}
    for i,(key,n) in enumerate([('train',200),('val',50),('test',100)]):
        rows = sample(n,base+i)
        y = rows[:,0].astype(int)
        ds[key] = render(rows,7).reshape(-1,49),y
    rows[:,2] += 1/7
    ds['shift'] = render(rows,7).reshape(-1,49),y
    return ds


def run(w,seed,base,ds,kind='ring_center'):
    layer,p = setup(w,seed,kind)
    p,r = fit(layer,seed,ds,initial=p,epochs=20,lr=.025,shuffle_seed=base+300)
    r.update(width=w,seed=seed,base=base,kind=kind,weights=[v.tolist() for v in p],
             params=sum(a.size for a in p),mac=6*w*(49+4))
    for key in ('test','shift'):
        x,y = ds[key]
        t = process_time()
        for _ in range(10):
            z = forward(layer,p,x)[0]
        elapsed = process_time()-t
        pred = z.argmax(1)
        r[key] = metrics(y,pred)
        r[key].update(us=elapsed*1e5/len(x),ce=(np.logaddexp.reduce(z,1)-z[np.arange(len(y)),y]).mean())
        if key=='test':
            ref = pred
        else:
            r['flip'] = (ref!=pred).mean()
    z = forward(layer,p,np.zeros((1,49)))[0][0]
    r['blank_prob'] = np.exp(z-np.logaddexp.reduce(z)).tolist()
    return r


def main(stage):
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        kind = dict(gabor='gabor_center',residual='residual').get(stage,'ring_center')
        for i,base in enumerate(BASES):
            ds = images(base)
            for w in STAGES[stage]:
                jobs = [pool.submit(run,w,821+3*i+j,base,ds,kind) for j in range(3)]
                rows.extend(j.result() for j in jobs)
                print(base,w,[round(float(r['test']['acc']),3) for r in rows[-3:]],flush=True)
    save('local82_'+stage+'.json',dict(rows=rows))


if __name__=='__main__':
    main(sys.argv[1])
