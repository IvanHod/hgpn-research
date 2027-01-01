"""Known-bank metric check using only the four bounded shape coordinates."""
from time import process_time
import numpy as np
from .local83 import rows,setup,seams,rate,save,out
from .model import forward
from .edge_decode import decode


def normalize(layer,p,bounded,places=None):
    a = (rate(layer,p[1])[...,None]*layer.fields(p[0])[1])[:,2:].reshape(-1,49)
    u,d,_ = np.linalg.svd(a,full_matrices=False)
    assert d[-1]>1e-10*d[0]
    z = bounded.copy() if places is None else np.round(bounded,places)
    z[...,1] = (z[...,1]-.05)/.95
    clipped = np.count_nonzero((z<=0)|(z>=1))
    eps = 0 if places is None else .5*10**(-places)
    z = np.clip(z,eps,1-eps)
    q = np.log(z)-np.log1p(-z)
    return (q-p[0][:,2:]).reshape(len(q),-1)@u/d,int(clipped)


def predict(v,y,g):
    pred = np.zeros_like(y[512:])
    for side in range(4):
        a,b = g[:512]==side,g[512:]==side
        pred[b] = decode(v[:512][a],y[:512][a],v[512:][b])
    return pred


def main():
    doc,raw = [],[]
    for series,base in enumerate((183091,183101)):
        x,y,g,_ = map(np.concatenate,zip(seams(base,True),seams(base+1,True)))
        gram = x@x.T
        pixel = predict(x,y,g)
        for r in rows(series):
            if r['width']<16:
                continue
            start = process_time()
            layer,_ = setup(r['width'],r['seed'])
            p = list(map(np.asarray,r['weights']))
            z = forward(layer,p,x)[1][2].reshape(len(x),-1,6)[...,2:]
            row = dict(seed=r['seed'],width=r['width'],base=base)
            errors = [pixel-y[512:],predict(z.reshape(len(x),-1),y,g)-y[512:]]
            for n in (None,6,4):
                v,count = normalize(layer,p,z,n)
                pred = predict(v,y,g)
                relative = np.linalg.norm(v@v.T-gram)/np.linalg.norm(gram)
                if n is None:
                    assert relative<1e-9 and count==0
                    np.testing.assert_allclose(pred,pixel,atol=1e-8,rtol=0)
                row[str(n)] = dict(clipped=count,gram_error=relative,max_diff=abs(pred-pixel).max())
                errors.append(pred-y[512:])
            raw.append(errors)
            row['cpu'] = process_time()-start
            doc.append(row)
    save('local83_metric.json',dict(rows=doc,modes=['pixel','shape','normalized','six','four']))
    np.savez_compressed(out/'local83_metric.npz',errors=np.array(raw))


if __name__=='__main__':
    main()
