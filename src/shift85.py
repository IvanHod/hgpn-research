"""Rerender paired 5x5 views. CPU only."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .local82_train import setup, fit, forward, save
from .shapes import sample, render
from .run import out
from .dual_run import read

BASE = (185011, 185051)
WIDTHS = (4, 8, 16)
DIST = (0, .1, .2, .3, .5, 1)
MOVES = [(0, 0)]+[(d*i, d*j) for d in DIST[1:] for i,j in ((1,0),(-1,0),(0,1),(0,-1))]


def grid(layer, dx=0, dy=0, n=5):
    u = (np.arange(n)+.5)*5/n-2.5
    layer.x, layer.y = [a.ravel()*np.sqrt(2)/5 for a in np.meshgrid(u+dx, u+dy)]
    layer.r = np.hypot(layer.x, layer.y)
    return layer


def raster(rows, move):
    a = rows.copy()
    a[:, 2:4] += np.asarray(move)*.4
    a[:, 2:6] *= 5/9
    full = render(a, 9, ss=10)
    x = full[:, 2:7, 2:7].reshape(-1, 25)
    return x, np.isclose(x.sum(1), full.sum((1, 2)), atol=1e-12, rtol=0)


def panel(base):
    train, test = sample(200, base), sample(100, base+1)
    x = raster(train, MOVES[0])[0]
    rng = np.random.default_rng(base+2)
    moves = rng.choice(MOVES, len(x)).astype(float)
    moves[rng.random(len(x)) < .5] = 0
    a = raster(train, moves)[0]
    v, mask = map(np.stack, zip(*(raster(test, m) for m in MOVES)))
    return x, a, train[:,0].astype(int), v, mask & mask[0], test[:,0].astype(int)


def groups(mask):
    for i,d in enumerate(DIST):
        sl = slice(0,1) if not i else slice(4*i-3,4*i+1)
        yield str(d), sl, mask[sl]


def metrics(z, y, mask):
    pred = z.argmax(-1)
    info = {}
    for key, sl, valid in groups(mask):
        for name, keep in [('all', np.ones_like(valid)), ('inside', valid)]:
            t = np.broadcast_to(y, keep.shape)[keep]
            p = pred[sl][keep]
            b = np.broadcast_to(pred[0], keep.shape)[keep]
            a = z[sl][keep]
            cm = np.bincount(4*t+p, minlength=16).reshape(4,4)
            info[name+key] = dict(n=len(t), cm=cm.tolist(), acc=(p==t).mean(),
                macro=(cm.diagonal()/cm.sum(1)).mean(), flip=(p!=b).mean(),
                lost=((b==t)&(p!=t)).mean(), gained=((b!=t)&(p==t)).mean(),
                ce=(np.logaddexp.reduce(a,1)-a[np.arange(len(t)),t]).mean())
    return info


def train(i, bases=BASE, first_seed=851, tag="shift85"):
    x, aug, y, v, mask, t = panel(bases[i])
    np.savez_compressed(f'/tmp/{tag}_{i}.npz', x=x, aug=aug, y=y, v=v, mask=mask, t=t)
    result = []
    for j in range(3):
        seed = first_seed+3*i+j
        for w in WIDTHS:
            layer, p = setup(w, seed)
            grid(layer)
            history = []
            # No validation selection, monitor training only.
            _, r = fit(layer, seed, dict(train=(x,y), val=(x,y)), initial=p,
                       epochs=20, lr=.025, shuffle_seed=seed+100, snapshots=history)
            p = history[-1]
            z = forward(layer,p,v.reshape(-1,25))[0].reshape(len(v),-1,4)
            m = metrics(z,t,mask)
            result.append(dict(seed=seed, w=w, i=i, params=36*w+4, mac=174*w,
                               weights=[b.tolist() for b in p], original=m, cpu=r['train_cpu_s']))
            print(seed,w,*[round(m[k]['acc'],3) for k in ('all0','all0.5','inside0.5')],flush=True)
    save(f'{tag}_{i}.json', dict(rows=result, moves=MOVES,
         raster=[dict(rmse=np.mean((u-v[0])**2)**.5, inside=int(k.sum()),
                      mass_change=np.abs((u-v[0]).sum(1)[k]).max()) for u,k in zip(v,mask)]))


def load(i, tag="shift85"):
    return read(f'{tag}_{i}')['rows'], np.load(f'/tmp/{tag}_{i}.npz')


if __name__ == '__main__':
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(train, range(2)))
