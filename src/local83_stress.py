"""Paired shifts, noise and separate diagnostic heads for unseen shape families."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .local83 import rows,setup,save,extract,kernels
from .shapes import sample,render
from .model import forward,sigmoid
from .run import metrics


def data(base):
    def draw(seed,n,offset):
        p = sample(n,seed)
        y = p[:,0].astype(int)
        p[:,0] += offset
        x = render(p,7).reshape(-1,49)
        p[:,2] += 1/7
        return x,render(p,7).reshape(-1,49),y
    train,_,yt = draw(base+4,100,4)
    test,shift,y = draw(base+5,100,4)
    old,moved,labels = draw(base+6,100,0)
    noise = np.random.default_rng(base+7).uniform(0,.02,old.shape)
    assert not set(map(bytes,train)).intersection(map(bytes,test))
    return train,yt,test,shift,y,old,moved,labels,noise


def response(layer,p,x):
    logits,(q,_,_) = forward(layer,p,x)
    prob = np.exp(logits-np.logaddexp.reduce(logits,1)[:,None])
    return prob,q,layer.fields(q)[0]


def sensitivity(before,after):
    prob,q,f = before
    z,v,h = after
    phase = v[...,1]-q[...,1]
    delta = np.arctan2(np.sin(phase),np.cos(phase))
    amp = sigmoid(v[...,0])-sigmoid(q[...,0])
    return dict(phase_rms=np.sqrt(np.mean(delta**2)),amp_rms=np.sqrt(np.mean(amp**2)),
                phase_over_pi=np.mean(abs(phase)>np.pi),field_rms=np.sqrt(np.mean((h-f)**2)),
                flip=np.mean(prob.argmax(1)!=z.argmax(1)),confidence=z.max(1).mean(),
                predicted=np.bincount(z.argmax(1),minlength=4).tolist())


def run(row,ds):
    t = process_time()
    train,yt,test,shift,y,old,moved,labels,noise = ds
    w = row['width']
    layer,_ = setup(w,row['seed'])
    p = list(map(np.asarray,row['weights']))
    ref = response(layer,p,old)
    blank = response(layer,p,noise*0)
    doc = dict(seed=row['seed'],width=w,base=row['base']+1000,
               blank=blank[0][0].tolist(),new_confidence=response(layer,p,test)[0].max(1).mean())
    for k,x in [('shift',moved),('noise',np.minimum(1,old+noise)),('background',noise)]:
        after = response(layer,p,x)
        doc[k] = sensitivity(blank if k=='background' else ref,after)
        if k!='background':
            doc[k]['metrics'] = metrics(labels,after[0].argmax(1))
            doc[k]['ce'] = -np.log(after[0][np.arange(len(labels)),labels]).mean()
    random = np.random.default_rng(row['seed']+7000).normal(size=(49,6*w))/7
    v,_ = extract(layer,p,np.concatenate([train,test,shift]),random)
    doc['probes'] = {}
    for key,a in v.items():
        z = kernels(a[:400],np.eye(4)[yt],a[400:]).reshape(2,2,400,4)
        doc['probes'][key] = [[metrics(y,b.argmax(1)) for b in pair] for pair in z]
    doc['cpu'] = process_time()-t
    return doc


if __name__=='__main__':
    result = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for series in (0,1):
            ds = data(183011+40*series)
            jobs = [pool.submit(run,row,ds) for row in rows(series) if row['width'] in (16,32)]
            result.extend(j.result() for j in jobs)
    save('local83_stress.json',dict(rows=result))
