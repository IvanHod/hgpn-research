"""OPENBLAS_NUM_THREADS=1 python -m src.boundaries"""
import numpy as np
from .tiles import checkpoint, encode
from .run import render, sample, save
from .mixed import inside


def experiment(seed,models,ss):
    rows = sample(60,seed)
    rows[:,4:6] *= .39
    runs = []
    for axis in (2,3):
        views = []
        for center in (-4/7,0,4/7):
            for side in (-1,1):
                v = rows.copy()
                v[:,2:4] = -.5
                v[:,axis] = center+side/28
                views.append(v)
        valid = np.array([all(inside(r) for r in group) for group in zip(*views)])
        labels = rows[valid,0]
        x = np.stack([render(v[valid],14,ss) for v in views])
        dx = np.linalg.norm((x[1::2]-x[::2]).reshape(3,len(labels),-1),axis=-1)
        np.testing.assert_allclose(dx, np.tile(dx[1],(3,1)),atol=1e-10)
        for model_seed in models:
            model = checkpoint(model_seed)
            q,h = encode(x.reshape(-1,14,14),model)
            for key,values in [('features',model[0].features(q)),('fields',h)]:
                v = values.reshape(6,len(labels),-1)
                dy = np.linalg.norm(v[1::2]-v[::2],axis=-1)
                inner = (dy[0]+dy[2])/2
                edge = dy[1]
                stats = []
                for mask in [labels>=0]+[labels==i for i in range(4)]:
                    stats.append(dict(n=int(mask.sum()),input=dx[1,mask].mean(),
                                      inside=inner[mask].mean(),cross=edge[mask].mean(),
                                      fraction=(edge[mask]>inner[mask]).mean()))
                runs.append(dict(axis=axis,model=model_seed,key=key,stats=stats))
        print(seed,axis,len(labels))
    for key in ('features','fields'):
        for axis in (2,3):
            a = np.array([[[s['inside'],s['cross'],s['fraction']] for s in r['stats']]
                          for r in runs if r['key']==key and r['axis']==axis])
            print(key,axis,a.mean(0).round(3),a[:,0,:2].round(3))
    save(f'boundary_{seed}.json',dict(seed=seed,ss=ss,runs=runs))


if __name__=='__main__':
    experiment(35002,(11,22,33,44,55,66),5)
    experiment(35003,(11,22,33,44,55,66),9)
