"""OPENBLAS_NUM_THREADS=1 python -m src.dual_run first|repeat"""
import sys
from time import process_time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .step_run import read, s, probe, out, radial
from .dual_pairs import dataset
from .brightness import transform
from .tiles import split


def pack(a):
    # Isometry for the Frobenius inner product of symmetric operators.
    i,j = np.triu_indices(a.shape[-1])
    return a[...,i,j]*np.where(i==j,1.,np.sqrt(2.))


def permute(a,order):
    return a[np.arange(len(a))[:,None],order]


def features(layers,p,x,order):
    _,b,norm,_,g,j,score,_,_,grad = s.first_score(layers,p,x)
    u,d,_ = np.linalg.svd(b,full_matrices=False)
    mask = d>1e-10*d[...,:1]
    u = u*mask[...,None,:]
    fixed = dict(pixel=split(x),H=b*norm,span=pack(u@u.swapaxes(-1,-2)),
                 ridge=pack(s.project(b,np.eye(49))[0]))
    moved = {k:permute(v,order) for k,v in fixed.items()}
    alt,dg,_ = s.fit_score(permute(b,order),g,True)
    for dest,val,direction in [(fixed,score,grad),(moved,alt,np.einsum('btpo,dtpo->bod',dg,j))]:
        dest['score'] = val
        dest['G'] = p[2]+4*s.sigmoid(p[3])*direction
    return fixed,moved,mask.sum(-1),d[...,0]/np.maximum(d[...,-1],1e-15)


def extract(layers,p,x,order):
    blocks = {}
    ranks,condition = [],[]
    for a,o in zip(np.split(x.reshape(-1,14,14),40),np.split(order,40)):
        fixed,moved,r,c = features(layers,p,a,o)
        ranks.append(r)
        condition.append(c)
        for k in fixed:
            pair = np.stack([fixed[k],moved[k]]).reshape(2,16,2,-1)
            blocks.setdefault(k,[]).append(pair[:,:,0]-pair[:,:,1])
    return ({k:np.concatenate(v,axis=1) for k,v in blocks.items()},
            np.bincount(np.ravel(ranks),minlength=9),np.quantile(condition,[.5,.99,1]))


def run(row,data):
    start = process_time()
    layers,_ = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    result,calibration = {},{}
    for group,(images,y,order) in data.items():
        for mode,x in images.items():
            tag = group+'_'+mode+'_'
            diffs,result[tag+'rank'],result[tag+'condition'] = extract(layers,p,x,order)
            for k,(a,b) in diffs.items():
                def predict(train,labels,test):
                    return probe(train,labels,test[128:]).reshape(4,128)*y[1:]
                predictions = [predict(t[:128],y[0],v) for t,v in [(a,a),(b,b),(a,b)]]
                if group=='dual':
                    calibration[mode,k] = a[:128].copy(),y[0]
                else:
                    predictions.append(predict(*calibration[mode,k],a))
                result[tag+k] = np.stack(predictions)
            del diffs
    result['cpu'] = process_time()-start
    return result


def main(name):
    base = dict(first=178011,repeat=178051)[name]
    rows = read('visible_geo_unit')['runs']
    doc = dict(base=base,seeds=[r['seed'] for r in rows])
    data = {}
    for group,seed in [('dual',base),('ordinary',base+10)]:
        x,y,d,_ = dataset(seed,group=='ordinary')
        v = transform(x)
        images = dict(M=v['mass'],R=v['joint'])
        order = np.random.default_rng(seed+9000).random((640,4)).argsort(1)
        data[group] = images,y,order.repeat(2,0)
        r = radial(images['M'])
        doc[group+'_radius'] = np.dstack([d,(r[:,:,0]-r[:,:,1])*y])
        doc[group+'_order'] = order
        doc[group+'_y'] = y
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run,row,data) for row in rows]
        runs = [job.result() for job in jobs]
    for k in runs[0]:
        doc[k] = np.stack([a[k] for a in runs])
        assert np.isfinite(doc[k]).all()
    np.savez_compressed(out/f'dual_{name}.npz',**doc)
    print(doc['cpu'])


if __name__=='__main__':
    main(sys.argv[1])
