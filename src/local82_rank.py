"""Rank of the exact affine map to raw adapted coordinates; not a training loss."""
import numpy as np
from .local82_probe import setup,forward,read,save,seams
from .model import rate


def audit(row):
    w = row['width']
    layer,_ = setup(w,row['seed'],row['kind'])
    p = list(map(np.asarray,row['weights']))
    j = layer.fields(p[0])[1]
    a = (rate(layer,p[1])[...,None]*j).reshape(-1,49)
    x = seams(row['base']+111,True)[0]
    def raw(images):
        return forward(layer,p,images)[1][0].reshape(len(images),-1)
    err = abs(raw(x)-raw(np.zeros((1,49)))-x@a.T).max()
    assert err<1e-11
    u,d,v = np.linalg.svd(a,full_matrices=False)
    rank = int((d>d[0]*1e-10).sum())
    residual = x-(x@v[:rank].T)@v[:rank]
    return dict(seed=row['seed'],width=w,kind=row['kind'],rank=rank,
                singular=d.tolist(),condition=d[0]/d[rank-1],max_error=err,
                relative_null=np.linalg.norm(residual)/np.linalg.norm(x))


if __name__=='__main__':
    doc = {}
    for stage in ('start','wide','gabor','residual'):
        for row in read('local82_'+stage)['rows']:
            doc.setdefault(row['kind']+str(row['width']),[]).append(audit(row))
    for k,rows in doc.items():
        print(k,[(m,min(r[m] for r in rows),max(r[m] for r in rows))
                 for m in ('rank','condition','relative_null')])
    save('local82_rank.json',doc)
