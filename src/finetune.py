"""Run with OPENBLAS_NUM_THREADS=1 python -m src.finetune."""
import numpy as np
from .width import Layer, init, subset, forward, fit, data, sample, keys, evaluate, save


def stage(n, initial, splits, seed, shuffle):
    layer = Layer(7, list(range(1,n+1)), True)
    path = []
    best, info = fit(layer, seed, splits, shuffle_seed=shuffle, initial=initial, snapshots=path)
    return best, path[-1], info


def experiment(tag, splits, seeds):
    train, val, test = splits
    ds = dict(train=data(sample(400,train)), val=data(sample(100,val)))
    assert not keys(ds['train']) & keys(ds['val'])
    records = []

    def record(method, n, p, info=None):
        records.append(dict(info or {}, seed=seed, method=method, orders=list(range(1,n+1)),
                            weights=[a.tolist() for a in p]))

    for seed in seeds:
        layer = Layer(7,[1,2,3,4],True)
        initial = init(layer, seed)
        for n in (4,3,2):
            best, last, first = stage(n, subset(initial,range(n)), ds, seed, 17001)
            record('first', n, best, first)
            record('boundary', n, last)
            if n == 4:
                full = last
                mean = forward(layer, full, ds['train'][0])[1][2].mean(0)
            starts = [('scratch', last)]
            if n < 4:
                pruned = subset(full, range(n), mean)
                record('pruned', n, pruned)
                starts.append(('transfer', pruned))
            for name, start in starts:
                best2, last2, second = stage(n, start, ds, seed, 17002)
                record(name, n, best2, second)
                record(name+'_last', n, last2)
    safe = evaluate(records, splits, test)
    save(tag+'.json',dict(splits=splits, shuffle=[17001,17002],safe=safe,runs=records))


if __name__ == '__main__':
    experiment('tune', (19019,19020,20020), (77,88,99,111,122,133))
    experiment('tune_check', (21001,21002,21003), (141,152,163,174,185,196))
