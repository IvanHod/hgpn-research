"""Fixed-budget contrast experiment on frozen-size first-layer banks."""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .local82_train import setup, images, fit, forward, save

ARMS = ('base', 'background', 'contrast')
BASES = (184011, 184051)


def training(ds, base, arm):
    x, y = ds['train']
    rng = np.random.default_rng(base+3)
    if arm == 'base':
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), 50, replace=False)
                              for c in range(4)])
        a, b = x[idx], y[idx]
    else:
        a, b = rng.uniform(0, .02, (200, 49)), np.full(200, 4)
        if arm == 'contrast':
            x = x*rng.uniform(.25, 1, (len(x), 1))
    return dict(train=(np.vstack([x, a]), np.r_[y, b]), val=ds['val'])


def evaluate(z, y):
    pred = z.argmax(1)
    cm = np.bincount(y*5+pred, minlength=25).reshape(5, 5)
    present = cm.sum(1) > 0
    score = dict(cm=cm.tolist(), acc=(pred == y).mean(),
                 macro_recall=(cm.diagonal()[present]/cm.sum(1)[present]).mean(),
                 reject=(pred == 4).mean(),
                 confidence=np.exp(z.max(1)-np.logaddexp.reduce(z, 1)).mean())
    if y.max() < 4 or z.shape[1] == 5:
        score['ce'] = (np.logaddexp.reduce(z, 1)-z[np.arange(len(y)), y]).mean()
    if y.max() < 4:
        score['forced_acc'] = (z[:, :4].argmax(1) == y).mean()
    return score


def run(job):
    base, seed, arm = job
    ds = images(base)
    layer, p = setup(32, seed)
    if arm != 'base':
        p[2] = np.pad(p[2], ((0, 0), (0, 1)))
        p[3] = np.pad(p[3], (0, 1))
    snapshots = []
    _, r = fit(layer, seed, training(ds, base, arm), initial=p, epochs=20,
               lr=.025, shuffle_seed=base+300, snapshots=snapshots)
    p = snapshots[-1]
    r['best_val_epoch'] = r.pop('epoch')
    r.update(epoch=20, seed=seed, base=base, arm=arm, width=32, kind='ring_center',
             params=sum(a.size for a in p), mac=192*(49+len(p[3])),
             weights=[a.tolist() for a in p])
    t = process_time()
    for gain in (1, .5, .25, .125):
        for name in ('test', 'shift'):
            x, y = ds[name]
            z = forward(layer, p, x*gain)[0]
            m = evaluate(z, y)
            if name == 'test':
                ref = z.argmax(1)
            else:
                m['flip'] = (ref != z.argmax(1)).mean()
            r[name+str(gain)] = m
    noise = np.random.default_rng(base+4).random((400, 49))
    for scale in (0, .02, .10):
        z = forward(layer, p, noise*scale)[0]
        r['noise'+str(scale)] = evaluate(z, np.full(len(z), 4))
    r['eval_cpu_s'] = process_time()-t
    return r


def main(i):
    jobs = [(BASES[i], 841+3*i+j, arm) for arm in ARMS for j in range(3)]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(run, jobs))
    save(f'local84_{i}.json', dict(rows=rows))
    for r in rows:
        print(r['arm'], r['seed'], *[round(r[k]['acc'], 3) for k in
              ('test1', 'shift1', 'test0.25', 'shift0.25', 'noise0.02', 'noise0.1')])


if __name__ == '__main__':
    main(int(sys.argv[1]))
