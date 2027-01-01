"""Compare readouts with frozen banks, including shared-weight pixel decoding."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .shift86 import panel, save
from .shift85 import grid, setup, forward, metrics
from .shift85_heads import inputs, head, net
from .model import rate


def recover(layer,p,features,dtype):
    """Only the four stored shape coordinates are rounded. Decoder stays float64."""
    m = (rate(layer,p[1])[...,None]*layer.fields(p[0])[1])[:,2:].reshape(-1,25)
    assert np.linalg.matrix_rank(m)==25
    f = features.reshape(-1,len(p[0]),6)[...,2:].astype(dtype).astype(float)
    f[...,1] = (f[...,1]-.05)/.95
    clipped = int(((f<=0)|(f>=1)).sum())
    f = np.clip(f,1e-12,1-1e-12)
    rhs = (np.log(f/(1-f))-p[0][:,2:]).reshape(len(f),-1)
    return np.linalg.lstsq(m,rhs.T,rcond=1e-10)[0].T,clipped


def predict(weights,x):
    return net(weights,inputs(x.reshape(-1,x.shape[-1]),'mlp')).reshape(*x.shape[:2],4)


def run(seed):
    rows,data = panel((seed-861)//3)
    x,aug,y,v,t,mask = [data[k] for k in ('x','aug','y','v','t','mask')]
    results,precision = [],[]
    for row in [None]+[r for r in rows if r['seed']==seed]:
        w = row['w'] if row else 0
        if w:
            layer = grid(setup(w,seed)[0])
            p = list(map(np.asarray,row['weights']))
            def encode(u):
                return forward(layer,p,u.reshape(-1,25))[1][-1].reshape(*u.shape[:-1],6*w)
            a,b,c = map(encode,(x,aug,v))
        else:
            a,b,c = x,aug,v
        modes = ['linear','mlp','wide','uncentered'] if w else ['linear','mlp','cnn']
        for name in modes:
            mode = 'mlp' if name in ('wide','uncentered') else name
            mean = 0 if name=='uncentered' else a.mean(0)
            for j,u in enumerate((a,b)):
                weights = []
                report = head(u-mean,y,c-mean,t,mask,mode,seed,
                              13 if name=='wide' else None,weights)
                report.update(seed=seed,w=w,mode=name,aug=j)
                results.append(report)
                if name=='mlp' and j:
                    direct = predict(weights,c-mean)
                    if not w:
                        pixel_weights,pixel_z = weights,direct
                    elif w>=8:
                        for dtype in (np.float64,np.float32,np.float16):
                            start = process_time()
                            rec,clipped = recover(layer,p,c,dtype)
                            cpu = process_time()-start
                            rec = rec.reshape(v.shape)
                            z = predict(pixel_weights,rec-x.mean(0))
                            rounded = c.reshape(*c.shape[:2],w,6).copy()
                            rounded[...,2:] = rounded[...,2:].astype(dtype)
                            alt = predict(weights,rounded.reshape(c.shape)-mean)
                            precision.append(dict(seed=seed,w=w,dtype=dtype.__name__,
                                cpu=cpu,clipped=clipped,rmse=np.sqrt(np.mean((rec-v)**2)),
                                max_error=np.max(np.abs(rec-v)),
                                disagree=(z.argmax(-1)!=pixel_z.argmax(-1)).mean(),
                                direct_disagree=(alt.argmax(-1)!=direct.argmax(-1)).mean(),
                                scores=metrics(z,t,mask)))
    return results,precision


if __name__ == '__main__':
    with ProcessPoolExecutor(3) as pool:
        heads,prec = zip(*pool.map(run,range(861,867)))
    save('shift86_heads.json',dict(rows=sum(heads,[])))
    save('shift86_precision.json',dict(rows=sum(prec,[])))
