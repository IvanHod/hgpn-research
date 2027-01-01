"""Frozen-bank diagnostics. No geometry targets in training."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from scipy.stats import rankdata
from .local84 import images, setup, forward, save
from .local82_probe import calibration, read
from .local83 import jacobian
from .model import sigmoid


def physical_jac(q, a):
    s = sigmoid(q)
    j = (s*(1-s))[..., None]*a
    j[:, :, 3] *= .95
    c, d = np.cos(q[..., 1:2]), np.sin(q[..., 1:2])
    amp = s[..., :1]
    da = j[:, :, 0].copy()
    j[:, :, 0] = c*da-d*amp*a[:, 1]
    j[:, :, 1] = d*da+c*amp*a[:, 1]
    return j.reshape(len(q), -1, 49)


def conditions(layer, p, x):
    chunks = []
    for start in range(0, len(x), 16):
        u = x[start:start+16]
        a, j = jacobian(layer, p, u)
        q = forward(layer, p, u)[1][0]
        cols = []
        for m in (physical_jac(q, a), j):
            eig = np.linalg.eigvalsh(m.transpose(0, 2, 1)@m)
            assert (eig[:, 0] > 0).all()
            cols.append(np.sqrt(eig[:, -1]/eig[:, 0]))
        chunks.append(np.column_stack(cols))
    return np.vstack(chunks)


def association(x, y, cond, ce):
    # Partial rank correlation within class, then equal class weighting.
    rho = []
    for c in range(4):
        ix = y == c
        ranks = rankdata(np.column_stack((cond[ix], ce[ix])), axis=0)
        a = np.column_stack((np.ones(ix.sum()), rankdata(np.linalg.norm(x[ix], axis=1))))
        res = ranks-a@np.linalg.lstsq(a, ranks, rcond=None)[0]
        rho.append(np.corrcoef(res.T)[:2, 2])
    return dict(by_class=np.array(rho).tolist(), rho=np.mean(rho, 0).tolist(),
                median=np.median(cond, 0).tolist())


def probe(row):
    start = process_time()
    layer, _ = setup(32, row['seed'])
    p = list(map(np.asarray, row['weights']))
    ds = images(row['base'])
    r = {k:row[k] for k in ('seed', 'base', 'arm')}
    rng = np.random.default_rng(row['base']+5)
    for name in ('test', 'shift'):
        u, y = ds[name]
        for gain in (1, .25):
            x = u*gain
            z = forward(layer, p, x)[0]
            ce = np.logaddexp.reduce(z, 1)-z[np.arange(len(y)), y]
            d = association(x, y, conditions(layer, p, x), ce)
            scrambled = rng.permuted(x, axis=1)
            np.testing.assert_allclose(np.sort(x), np.sort(scrambled))
            pred = forward(layer, p, scrambled)[0].argmax(1)
            d.update(scrambled_reject=(pred == 4).mean(),
                     scrambled_counts=np.bincount(pred, minlength=5).tolist())
            r[name+str(gain)] = d
    r['sensitivity_cpu'] = process_time()-start
    doc, errors = calibration(row)
    r['geometry'] = doc
    r['rmse'] = {k:np.sqrt((v*v).mean(1)).tolist() for k,v in errors.items()}
    return r


if __name__ == '__main__':
    rows = [r for i in (0, 1) for r in read('local84_'+str(i))['rows']]
    with ProcessPoolExecutor(3) as pool:
        save('local84_probe.json', dict(rows=list(pool.map(probe, rows))))
