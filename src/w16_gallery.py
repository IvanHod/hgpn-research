"""Read-only W16 inference on the two original gallery panels. No fitting."""
import csv
import json
from pathlib import Path
import numpy as np
from .carriers import start
from .shift85 import setup, grid, sample, raster, read, forward

ROOT = Path('results/w16_gallery')
MODELS = [(85,851,185012),(86,861,186012)]
NAMES = ['Прямая','Угол','Дуга','Крест']
SLUGS = ['line','angle','arc','cross']


def load(cycle,seed,test):
    row = read(f'shift{cycle}_0')['rows'][2]
    assert (row['seed'],row['w'],row['i']) == (seed,16,0)
    layer,initial = setup(16,seed)
    grid(layer)
    # Independently assemble the four original blocks and the head.
    q = np.vstack([start('ring_center',seed+1000*j)[1][0] for j in range(4)])
    q[:,5] = np.log((np.arange(16)+.5)/(15.5-np.arange(16)))
    expected = [q,np.zeros((16,6)),
                np.random.default_rng(seed+3000).normal(0,.2*np.sqrt(.5),(96,4)),np.zeros(4)]
    params = list(map(np.asarray,row['weights']))
    for a,b,c in zip(initial,expected,params,strict=True):
        np.testing.assert_allclose(a,b,atol=1e-14,rtol=0)
        assert c.shape == a.shape and np.isfinite(c).all()
    rows = sample(100,test)
    y = rows[:,0].astype(int)
    x,mask = map(np.stack,zip(*(raster(rows,d) for d in [(0,0),(.5,0)])))
    z,(adapted,_,_) = forward(layer,params,x.reshape(-1,25))
    pred = z.argmax(1).reshape(2,-1)
    ref = row['original']['all0']
    np.testing.assert_array_equal(np.bincount(4*y+pred[0],minlength=16).reshape(4,4),ref['cm'])
    ce = (np.logaddexp.reduce(z[:400],1)-z[np.arange(400),y]).mean()
    np.testing.assert_allclose(ce,ref['ce'],atol=1e-12,rtol=0)
    valid = mask.all(0)
    ids = np.stack([np.flatnonzero(valid & (y==k))[:4] for k in range(4)])
    before = forward(layer,initial,x[0,ids.ravel()])[1][0]
    return layer,initial[0],params[0],before,adapted.reshape(2,400,16,6),x,y,pred,valid,ids


def measures(h,base,y,valid):
    # Class-balanced test set, Euclidean field distances normalized per pixel.
    means = np.stack([h[0,y==k].mean(0) for k in range(4)])
    def rms(a):
        return np.sqrt((a*a).mean(axis=(0,2)))
    within = h[0]-means[y]
    between = means-means.mean(0)
    np.testing.assert_allclose(rms(h[0]-h[0].mean(0))**2,rms(within)**2+rms(between)**2)
    return np.column_stack([rms(between),rms(within),rms(h[1,valid]-h[0,valid]),
                            rms(h[0]-base),*[rms(within[y==k]) for k in range(4)]])


def audit(model,data):
    cycle,seed,test = model
    layer,q0,q,_,adapt,x,y,pred,valid,ids = data
    h = grid(layer).fields(adapt)[0]
    values = measures(h,layer.fields(q)[0],y,valid)
    assert values.shape==(16,8) and np.isfinite(values).all()
    path = ROOT/str(seed)
    path.mkdir(exist_ok=True,parents=True)
    with (path/'variation.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['H','between','within','shift','from_base',*SLUGS])
        for j,v in enumerate(values):
            writer.writerow([j+1,*[f'{a:.8f}' for a in v]])
    meta = dict(cycle=cycle,seed=seed,test=test,valid_count=int(valid.sum()),
                baseline_accuracy=float((pred[0]==y).mean()),examples=[
                    dict(id=int(i),truth=NAMES[y[i]],original=NAMES[pred[0,i]],
                         shifted=NAMES[pred[1,i]]) for i in ids.ravel()])
    (path/'examples.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    print(seed,meta['valid_count'],ids.tolist(),values[:,:4].argmax(0)+1,
          values[:,:4].max(0),values[:,:4].min(0))
    return values


if __name__=='__main__':
    for model in MODELS:
        audit(model,load(*model))
