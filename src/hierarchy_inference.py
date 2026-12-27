"""OPENBLAS_NUM_THREADS=1 python -m src.hierarchy_inference"""
from time import process_time
import json
import numpy as np
from .hierarchy import channels, setup, split, merge, forward, sigmoid
from .tiles import ring
from .run import sample, render, save, out


def compile_forward(layers,p):
    # Cache the affine maps while weights are frozen.
    maps = []
    for i,layer in enumerate(layers):
        q,u = p[2*i:2*i+2]
        j = layer.fields(q)[1]*(1.2*sigmoid(u))[...,None]
        maps.append((q.ravel(),j.reshape(q.size,-1).T.copy()))
    axis = (np.arange(7)+.5)*2/7-1
    x,y = (v.ravel() for v in np.meshgrid(axis,axis))

    weights = channels(p[4]) if len(p)==7 else None

    def predict(images):
        b = len(images)
        q,j = maps[0]
        a = (split(images).reshape(-1,49)@j+q).reshape(-1,4,6)
        if len(layers)==2:
            h = ring(a,x,y).reshape(b,4,4,49)
            q,j = maps[1]
            raster = merge(h,weights)
            if raster.ndim==3:
                a = np.einsum('bfp,pfd->bfd',raster,j.reshape(196,8,6))+q.reshape(8,6)
            else:
                a = (raster@j+q).reshape(b,8,6)
        return layers[-1].features(a).reshape(b,-1)@p[-2]+p[-1]
    return predict


def main():
    results = []
    for tag in ('hierarchy','hierarchy_check'):
        info = json.loads((out/(tag+'.json')).read_text())
        images = render(sample(200,info['splits'][2]),14)
        for r in info['runs']:
            layers = setup(r['depth'],r['seed'])[0]
            p = list(map(np.asarray,r['weights']))
            fast = compile_forward(layers,p)
            ref = lambda x: forward(layers,p,x)[0]
            error = max(abs(fast(x)-ref(x)).max() for x in np.split(images,8))
            assert error<1e-10
            times = []
            for fn in (ref,fast):
                start = process_time()
                for _ in range(20):
                    fn(images[:100])
                times.append((process_time()-start)*500)
            results.append(dict(tag=tag,depth=r['depth'],seed=r['seed'],error=error,us=times))
    for depth in (1,2):
        print(depth,np.mean([r['us'] for r in results if r['depth']==depth],0))
    print(max(r['error'] for r in results))
    save('hierarchy_inference.json',results)


if __name__=='__main__':
    main()
