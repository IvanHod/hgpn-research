"""Blind context matching. OPENBLAS_NUM_THREADS=1 python -m src.context_gain pilot"""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .residual_prior import calibrate, render, sample, split, stats, save
from .residual_run import query, model, seeds, panels, local, maps, norm2


def scores(g, projector, prior):
    """Rows are queries. Columns are original and partner target respectively."""
    unit = g / np.sqrt(np.maximum(norm2(g), 1e-14))[:, None]
    expected = (unit * (prior @ unit)).sum(1)
    raw = np.stack([(unit * (op @ unit)).sum(1)
                    for op in (projector, projector[np.arange(len(g)) ^ 1])], 1)
    return raw, raw - expected[:, None]


def margin(a):
    return (a[:, 0] - a[:, 1]).reshape(-1, 2).mean(1)


def evaluate(raw, gain, winner):
    idx = np.arange(len(raw))
    fixed = raw[idx, :, winner]
    np.testing.assert_allclose(margin(fixed), margin(gain[idx, :, winner]), atol=1e-13)
    np.testing.assert_allclose(margin(raw.mean(2)), margin(gain.mean(2)), atol=1e-13)
    result = {'switch': (raw.argmax(2) != gain.argmax(2)).reshape(-1, 4).mean(1)}
    for name, value in [('visible', fixed), ('mean', raw.mean(2)),
                        ('max', raw.max(2)), ('gain', gain.max(2))]:
        d = margin(value)
        result[name + '_margin'] = d
        result[name] = np.where(abs(d) < 1e-13, .5, d > 0)
        for j, key in enumerate(['true', 'rival']):
            result[name + '_' + key] = value[:, j].reshape(-1, 2).mean(1)
    result['delta'] = result['gain'] - result['max']
    return result


def experiment(layers, p, prior, x):
    # Second half supplies disjoint same-class contexts for the null.
    n = len(x) // 2
    b = local(layers, p, x)[0]
    proj = b[:n] @ maps(b[:n])[0][0]
    windows = []
    for h in range(4):
        g, _, winner = query(layers, p, b, h)
        r = {}
        for prefix, sl in [('', slice(0, n)), ('null_', slice(n, None))]:
            a = evaluate(*scores(g[sl, h], proj[:, h], prior[h]), winner[sl])
            r.update({prefix + k: v for k, v in a.items()})
        for k in ['gain', 'max', 'mean', 'visible']:
            r['context_' + k] = r[k] - r['null_' + k]
        windows.append(r)
    return {k: np.stack([r[k] for r in windows], 1) for k in windows[0]}


def run(source, seed, train, tests):
    start = process_time()
    layers, p = model(source, seed)
    prior = calibrate(layers, p, train)
    rows = [experiment(layers, p, prior, x) for x in tests]
    return rows, process_time() - start


def main(stage):
    ids = {'pilot': [169001, 169002], 'fresh': list(range(169003, 169009))}[stage]
    train = split(render(sample(128, 169000), 14))
    tests = [x for i in ids for _, mode, x in panels(i, 128) if mode == 'matched']
    assert len({x.tobytes() for batch in [train] + tests for x in batch}) == len(train) + 128*len(tests)
    report = dict(panels=ids, seeds=list(seeds), calibration=169000)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ['AC', 'AD', 'init']:
            jobs = [pool.submit(run, source, seed, train, tests) for seed in seeds]
            rows, times = zip(*(job.result() for job in jobs))
            report[source] = dict(cpu=times)
            for i, name in enumerate(['line', 'arc']):
                metrics = {k: stats([[r[j][k] for r in rows] for j in range(i, len(tests), 2)])
                           for k in rows[0][0]}
                report[source][name] = metrics
                print(source, name, {k: round(metrics[k]['mean'], 4) for k in
                      ['visible','mean','max','gain','null_gain','delta','switch']}, flush=True)
    save('context_' + stage + '.json', report)


if __name__ == '__main__':
    main(sys.argv[1])
