"""OPENBLAS_NUM_THREADS=1 python -m src.tile_audit"""
from time import process_time
import numpy as np
from .tiles import encode, lift, checkpoint, ring, global_fields, overlaps
from .run import save, sample, render


def audit():
    images = render(sample(8,35001),14)
    probes = np.concatenate([checkpoint(i)[1] for i in (44,55)])
    axis = (np.arange(14)+.5)/7-1
    x,y = (a.ravel() for a in np.meshgrid(axis,axis))
    runs = []
    for seed in (11,22,33):
        model = checkpoint(seed)
        t = process_time()
        for _ in range(20):
            q,h = encode(images,model)
            f = lift(h)
        us = (process_time()-t)*1e6/(20*len(images))
        err = abs(f-global_fields(q,x,y)).max()
        raster = f @ ring(probes,x,y).T/49
        exact = abs(raster-overlaps(q,probes,7,False)).max()
        assert max(err,exact)<1e-12
        ref = overlaps(q,probes,64)
        stats = {}
        for name,z in [('raster',raster),('mid21',overlaps(q,probes,21,False)),
                       ('gauss32',overlaps(q,probes,32)),('gauss48',overlaps(q,probes,48))]:
            d = abs(z-ref)
            stats[name] = [d.mean(),d.max(),np.linalg.norm(d)/np.linalg.norm(ref)]
        runs.append(dict(seed=seed,field_error=err,dot_error=exact,us=us,errors=stats))
        print(seed,err,exact,round(us,2),np.array(list(stats.values())).round(7))
    save('tile_audit.json',dict(data_seed=35001,probes=[44,55],runs=runs))


if __name__=='__main__':
    audit()
