"""OPENBLAS_NUM_THREADS=1 python -m src.readout_edges"""
import json
import numpy as np
from .readouts import out,extractor,NAMES,sample,save
from .mixed import inside
from .run import render


def edges(tag,seed):
    info = json.loads((out/(tag+'.json')).read_text())
    models = json.loads((out/(info['source']+'.json')).read_text())['runs']
    rows = sample(60,seed)
    rows[:,4:6] *= .39
    stats = []
    for axis in (2,3):
        views = []
        for center in (-4/7,0,4/7):
            for side in (-1,1):
                v = rows.copy()
                v[:,2:4] = -.5
                v[:,axis] = center+side/28
                views.append(v)
        valid = np.array([all(inside(r) for r in group) for group in zip(*views)])
        x = np.stack([render(v[valid],14,5) for v in views])
        dx = np.linalg.norm((x[1::2]-x[::2]).reshape(3,valid.sum(),-1),axis=-1)
        np.testing.assert_allclose(dx,np.tile(dx[1],(3,1)),atol=1e-10)
        for model in models:
            if model['depth']!=2:
                continue
            features = extractor(model)(x.reshape(-1,14,14))
            for r in info['runs']:
                if r['seed']!=model['seed']:
                    continue
                f = features[r['name']].reshape(6,valid.sum(),-1)
                w,b = map(np.asarray,r['weights'])
                pred = (f@w+b).argmax(-1)
                change = (pred[1::2]!=pred[::2]).mean(1)
                dy = np.linalg.norm(f[1::2]-f[::2],axis=-1).mean(1)
                stats.append(dict(axis=axis,n=int(valid.sum()),model=r['seed'],name=r['name'],
                                  distance=dy.tolist(),flip=change.tolist()))
    for name in NAMES:
        group = [s for s in stats if s['name']==name]
        print(tag,name,group[0]['n'],group[-1]['n'])
        for key in ('distance','flip'):
            a = np.array([s[key] for s in group]).reshape(2,3,3)
            vals = np.stack(((a[:,:,0]+a[:,:,2])/2,a[:,:,1]),axis=2)
            print(key,vals.mean(1).round(4),vals.mean((0,1)).round(4))
    save(tag+'_edges.json',dict(seed=seed,stats=stats))


if __name__=='__main__':
    edges('readouts',40001)
    edges('readouts_check',40002)
