"""Cycle 2. Run with OPENBLAS_NUM_THREADS=1 python -m src.mixed."""
import numpy as np
from .run import sample, render, cfg, Layer, fit, forward, metrics, save


def inside(row):
    """Extrema of the rotated centerline plus the round stroke radius."""
    label, t, x, y, r, w, _, a = row
    if label == 0:
        points = [(-r, 0), (r, 0)]
    elif label == 1:
        b = .5*r/np.tan(a)
        points = [(-r, b), (0, -b), (r, b)]
    elif label == 2:
        h = r*(.65+.3*a)
        radius = (r*r+h*h)/(2*h)
        limit = 2*np.arctan(h/r)
        # World-space tangent angle is t+b. Test all axis extrema.
        angles = [k*np.pi/2-t for k in range(-4, 5)]
        points = [(-r, h/2), (r, h/2)] + [
            (radius*np.sin(b), radius*(1-np.cos(b))-h/2)
            for b in angles if abs(b) <= limit]
    elif label == 3:
        points = [(-r, 0), (r, 0), (0, -r), (0, r)]
    else:
        raise ValueError(label)
    c, s = np.cos(t), np.sin(t)
    world = np.array(points) @ [[c, s], [-s, c]] + [x, y]
    return np.abs(world).max()+w/2 <= 1


def training(fraction):
    rows = sample(400, 1001)
    rng = np.random.default_rng(77)
    for label in range(4):
        idx = rng.permutation(np.flatnonzero(rows[:, 0] == label))
        rows[idx[:round(400*fraction)], 2:4] *= .20/.12
    return rows


def data(rows):
    return render(rows, 7).reshape(len(rows), -1), rows[:, 0].astype(int)


def keys(split):
    return {row.tobytes() for row in np.rint(split[0]*255).astype('uint8')}


def main():
    layer = Layer(7, cfg['orders'])
    val = data(sample(100, 2002))
    evaluations = {}
    seen = keys(val)
    for seed, axis in [(5005, 2), (6006, 3)]:
        base = sample(400, seed)
        moved = base.copy()
        moved[:, axis] += 1/7
        safe = np.array([inside(a) and inside(b) for a, b in zip(base, moved)])
        center = np.abs(base[:, 2:4]).max(1) <= .08
        outer = np.abs(moved[:, 2:4]).max(1) > .20
        masks = dict(all=np.ones(len(base), bool), safe=safe,
                     center=safe & center, outer=safe & outer)
        pair = [data(base), data(moved)]
        new = keys(pair[0]) | keys(pair[1])
        assert not seen & new
        seen |= new
        evaluations[str(seed)] = pair, masks
    for fraction in [0, .5, 1]:
        train = data(training(fraction))
        assert not keys(train) & seen
        for seed in cfg['model_seeds']:
            params, result = fit(layer, seed, dict(train=train, val=val))
            result.update(weights=[p.tolist() for p in params], fraction=fraction, seed=seed)
            for test, (pair, masks) in evaluations.items():
                p, q = [forward(layer, params, x)[0].argmax(1) for x, _ in pair]
                y = pair[0][1]
                result[test] = {k: dict(n=int(m.sum()), base=metrics(y[m], p[m]),
                                        moved=metrics(y[m], q[m]), flip=(p[m]!=q[m]).mean())
                                for k, m in masks.items()}
            save(f'mix{int(100*fraction)}_{seed}.json', result)


if __name__ == '__main__':
    main()
