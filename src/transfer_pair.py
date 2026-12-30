"""Same-location two-way assignment. No target information during adaptation."""
import numpy as np
from .transfer_run import model,panels,seeds,save,s
from .transfer import bank,adapt


def assignment(matrix):
    # matrix[image, context, target], each pair uses both possible targets.
    gap = (matrix[:,0,0]+matrix[:,1,1]-matrix[:,0,1]-matrix[:,1,0])/2
    return gap


def paired(layers,p,x,h):
    v = np.delete(np.arange(4),h)
    b = bank(layers,p,x)
    start,end,g = adapt(layers,p,b[:,v],v)
    target = b[:,h].reshape(-1,1,2,49,8)
    result = {}
    for key,fit,field in [('initial',start,np.broadcast_to(s.restrict(layers[1].fields(p[2])[0])[h],g[:,h].shape)),
                          ('adapted',end,g[:,h])]:
        field = field.reshape(-1,2,1,49,32)
        proj = s.project(target,field)[0]
        values = (field*proj).sum(-2)/((field*field).sum(-2)+s.EPS)
        index = fit.argmax(1).reshape(-1,2,1,1)
        chosen = np.take_along_axis(values,index,axis=-1)[...,0]
        result[key+'_best'] = assignment(chosen)
        result[key+'_mean'] = assignment(values.mean(-1))
    # Pixel seam discrepancy only as a data check, never passed into HGPN.
    images = x.reshape(-1,4,7,7)
    row,col = divmod(h,2)
    a = np.hstack([images[:,h^1,:,0 if not col else -1],images[:,h^2,0 if not row else -1,:]])
    b = np.hstack([images[:,h,:,-1 if not col else 0],images[:,h,-1 if not row else 0,:]])
    err = a.reshape(-1,2,1,14)-b.reshape(-1,1,2,14)
    result['seam'] = assignment(-np.square(err).mean(-1))
    return result


def main():
    rows = []
    for panel in (164003,164004):
        for label,name,x in panels(panel,128):
            if name=='natural':
                continue
            for source in ('init','AC','AD'):
                for seed in seeds:
                    layers,p = model(source,seed)
                    ds = [paired(layers,p,x,h) for h in range(4)]
                    data = {k:np.stack([d[k] for d in ds],1).tolist() for k in ds[0]}
                    rows.append(dict(panel=panel,label=label,name=name,source=source,seed=seed,data=data))
    save('transfer_pairs.json',rows)


if __name__=='__main__':
    main()
