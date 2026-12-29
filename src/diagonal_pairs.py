"""Compare matched XY and XYD predictions and test the spatial basis identity."""
import json
import sys
import numpy as np
from . import interactions as m
from .compare import dataset
from .run import metrics, out, save


def report(tag):
    doc = json.loads((out/(tag+'.json')).read_text())
    if tag=='diagonal':
        doc['runs'].extend(json.loads((out/'contrast_check.json').read_text())['runs'])
    x,y = dataset(doc['splits'])[1]['base']
    xy = m.centers(1)
    basis = np.stack([m.coordinate(xy,j) for j in 'xyd'])
    np.testing.assert_allclose(basis.T@basis,np.eye(4)-.25)
    results = []
    for s in (77,88,99):
        predictions = []
        for k in ('signed_set','xyd_set'):
            row, = [r for r in doc['runs'] if r['kind']==k and r['seed']==s]
            layers = m.setup(s,8,16,k)[0]
            p = list(map(np.asarray,row['weights']))
            logits,(_,_,_,cache) = m.forward(layers,p,x)
            pred = logits.argmax(1)
            assert metrics(y,pred)==row['full']
            predictions.append(pred)
        r,a = cache[2],cache[-1]
        # Equivalent contraction on centered, weighted projections per support.
        mu = np.einsum('bio,biod->bod',a,r.reshape(len(x),32,16,6))
        grouped = np.einsum('btwo,btwod->btod',a.reshape(len(x),4,8,16),
                            r-mu[:,None,None])
        weights = np.einsum('at,oad->tod',basis,p[4][:,6:].reshape(16,3,6))
        reconstructed = 4*(mu+np.einsum('btod,tod->bod',grouped,weights))
        error = np.max(np.abs(reconstructed-cache[5]))
        assert error < 1e-10
        original,new = predictions
        results.append(dict(seed=s,error=error,flip=(original!=new).mean(),
            fixed=np.bincount(y[(original!=y)&(new==y)],minlength=4).tolist(),
            lost=np.bincount(y[(original==y)&(new!=y)],minlength=4).tolist()))
    save(tag+'_pairs.json',results)
    print('max error',max(r['error'] for r in results))
    print('fixed/lost',*[np.sum([r[j] for r in results],0) for j in ('fixed','lost')])


if __name__=='__main__':
    report(sys.argv[1])
