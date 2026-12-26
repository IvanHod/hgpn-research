"""OPENBLAS_NUM_THREADS=1 python -m src.width"""
from itertools import combinations
from time import process_time
import numpy as np
from .selection import panel, keys, data, sample, metrics, save, fit, forward
from .model import Layer, init


def subset(params, keep, mean=None):
    q, alpha, w, bias = params
    mask = np.isin(np.arange(len(q)), keep)
    features = np.repeat(mask, 5)
    b = bias.copy()
    if mean is not None:
        b += mean[~features] @ w[~features]
    return [q[mask], alpha[mask], w[features], b]


def train_all(train_seed, val_seed, seeds, *, prefix=False):
    train, val = data(sample(400, train_seed)), data(sample(100, val_seed))
    assert not keys(train) & keys(val)
    runs = []
    for seed in seeds:
        initial = init(Layer(7, [1,2,3,4], True), seed)
        for n in (4,3,2):
            for keep in combinations(range(4), n):
                if prefix and keep != tuple(range(n)):
                    continue
                orders = [i+1 for i in keep]
                layer = Layer(7, orders, True)
                params, info = fit(layer, seed, dict(train=train, val=val),
                                   shuffle_seed=17001, initial=subset(initial, keep))
                candidates = [('fit', params, info)]
                if n == 4:
                    full = params
                    mean = forward(layer, full, train[0])[1][2].mean(0)
                else:
                    candidates.append(('prune', subset(full, keep, mean), {}))
                for method, p, record in candidates:
                    x, y = val
                    z = forward(layer, p, x)[0]
                    ce = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)), y]).mean()
                    runs.append(dict(record, seed=seed, orders=orders, method=method,
                                     ce=ce, weights=[a.tolist() for a in p]))
        print(seed, flush=True)
    return runs


def select(runs):
    groups = {}
    for r in runs:
        key = r['seed'], r['method'], len(r['orders'])
        if key not in groups or r['ce'] < groups[key]['ce']:
            groups[key] = r
    return list(groups.values())


def evaluate(runs, splits, test):
    images, safe = panel(test)
    seen = keys(data(sample(400,splits[0]))) | keys(data(sample(100,splits[1])))
    assert not any(seen & keys(pair) for pair in images.values())
    for r in runs:
        layer = Layer(7, r['orders'], True)
        params = list(map(np.asarray, r['weights']))
        x = images['base'][0]
        start = process_time()
        for _ in range(50):
            forward(layer, params, x)
        r['us'] = 1e6*(process_time()-start)/(50*len(x))
        for k, (x,y) in images.items():
            pred = forward(layer, params, x)[0].argmax(1)
            r[k] = metrics(y[safe], pred[safe])
            if k == 'base':
                r['full'] = metrics(y, pred)
    return int(safe.sum())


def experiment(tag, splits, seeds, *, prefix=False):
    runs = train_all(*splits[:2], seeds, prefix=prefix)
    chosen = select(runs)
    count = evaluate(chosen, splits, splits[2])
    save(tag+'.json', dict(splits=splits, shuffle=17001, safe=count, runs=runs))


if __name__ == '__main__':
    experiment('width', (1001,2002,18018), (11,22,33,44,55,66))
    experiment('width_prefix', (19019,19020,19021), (77,88,99,111,122,133), prefix=True)
