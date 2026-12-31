"""Paired transfer on common targets, original or tangent-matched pairing."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .visible_train import SEEDS, s, save
from .refit_report import read
from .transfer import sample, render, split, bank, adapt
from .tiles import CENTERS
from .trace_mass import normalize

IDS = tuple(range(170011, 170019))


def tangent(rows, h):
    label, theta, dx, dy, r, _, _, a = rows.T
    u, v = CENTERS[h]
    x = (u-dx)*np.cos(theta)+(v-dy)*np.sin(theta)
    y = (v-dy)*np.cos(theta)-(u-dx)*np.sin(theta)
    height = r*(.65+.3*a)
    radius = (r*r+height**2)/(2*height)
    end = 2*np.arctan(height/r)
    b = np.clip(np.arctan2(x, radius-y-height/2), -end, end)
    return (theta + np.where(label == 2, b, 0)) % np.pi


def panel(seed, label):
    rows = sample(1200, seed)
    rows = rows[rows[:, 0] == label][128:]
    x = split(render(rows, 14))
    ids = np.flatnonzero(x.sum(-1).min(1) >= 1)[:128]
    assert len(ids) == 128
    return rows[ids[:64]], x[ids]


def basis(b):
    u, d, _ = np.linalg.svd(b, full_matrices=False)
    return u*(d > 1e-10*d[..., :1])[..., None, :]


def winner(layers, p, b, h):
    visible = np.delete(np.arange(4), h)
    _, score, g = adapt(layers, p, b[:, visible], visible)
    return g[np.arange(len(g)), h, :, score.argmax(1)]


def assign(q, u, order):
    target = u[order]
    g = q[order]
    g = g / np.sqrt(np.maximum((g*g).sum(1, keepdims=True), 1e-14))
    def energy(a):
        return (np.einsum('npi,np->ni', a, g)**2).sum(1)
    diff = energy(target)-energy(target[np.arange(len(order)) ^ 1])
    d = diff.reshape(-1, 2).mean(1)
    return np.where(abs(d) < 1e-13, .5, d > 0)


def run(seed, weights, data):
    start = process_time()
    layers, initial = s.setup(seed, True, False)
    result = []
    for p in (initial, list(map(np.asarray, weights))):
        groups = []
        for rows, x in data:
            modes = []
            for tiles in (x, normalize(x, False)):
                b = bank(layers, p, tiles)
                u = basis(b[:64])
                windows = []
                for h in range(4):
                    q = winner(layers, p, b, h)
                    angle = tangent(rows, h)
                    windows.append([[assign(g, u[:, h], order) for g in np.split(q, 2)]
                                    for order in (np.arange(64), np.argsort(angle))])
                modes.append(windows)
            groups.append(modes)
        result.append(groups)
    return np.array(result), process_time()-start


def describe(x):
    # seed x panel. Resample the crossed factors independently, preserving pairs.
    rng = np.random.default_rng(170)
    i = rng.integers(len(SEEDS), size=(5000, len(SEEDS), 1))
    j = rng.integers(len(IDS), size=(5000, 1, len(IDS)))
    boot = x[i, j].mean((1, 2))
    return dict(mean=x.mean(), seed_sd=x.mean(1).std(ddof=1), by_seed=x.mean(1).tolist(),
                by_panel=x.mean(0).tolist(), ci=np.quantile(boot, [.025,.975]).tolist())


def main():
    data = [panel(i, label) for i in IDS for label in (0, 2)]
    assert len({a.tobytes() for _, x in data for a in x}) == 128*len(data)
    runs = read('visible_geo_unit')['runs']
    assert [r['seed'] for r in runs] == list(SEEDS)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(run, r['seed'], r['weights'], data) for r in runs]
        a, times = zip(*(job.result() for job in jobs))
    # Retain per-window counts, out of 32 pairs.
    counts = np.stack(a).sum(-1)
    out = dict(cpu=times, panels=IDS, seeds=SEEDS, counts=counts.tolist(),
               axes='seed,state,panel_class,mass,window,pairing,context')
    values = counts.mean(4)/32
    for c, label in enumerate(['line','arc']):
        angles = np.stack([tangent(rows, h) for rows, _ in data[c::2] for h in range(4)])
        for k, pairing in enumerate(['random','close']):
            t = np.sort(angles) if k else angles
            d = abs(t[:, ::2]-t[:, 1::2])
            out[label+'_'+pairing+'_degrees'] = np.degrees(np.minimum(d, np.pi-d)).mean()
            for m, mass in enumerate(['raw','unit']):
                z = values[:, :, c::2, m, k]
                before, after = z[:, 0], z[:, 1]
                changes = after-before
                row = dict(before=before[...,0], after=after[...,0], null=after[...,1],
                           delta=changes[...,0], context=after[...,0]-after[...,1],
                           interaction=changes[...,0]-changes[...,1],
                           vs_random=after[...,0]-values[:, 1, c::2, m, 0, 0])
                key = '_'.join([label, pairing, mass])
                out[key] = {name:describe(v) for name,v in row.items()}
                print(key, [round(float(v.mean()), 4) for v in row.values()], flush=True)
    save('visible_pairs.json', out)


if __name__ == '__main__':
    main()
