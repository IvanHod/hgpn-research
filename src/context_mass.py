"""New line pairs, paired local unit-mass intervention on queries and targets."""
from .context_gain import (split, render, sample, panels, seeds, run, ProcessPoolExecutor,
                           stats, save, np)
from .trace_mass import normalize


def main():
    ids = list(range(169009, 169013))
    train = split(render(sample(128, 169000), 14))
    xs = [x for i in ids for label, mode, x in panels(i, 128) if label == 0 and mode == 'matched']
    tests = xs + [normalize(x, False) for x in xs]
    report = dict(panels=ids, seeds=list(seeds))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ['AC', 'AD', 'init']:
            jobs = [pool.submit(run, source, seed, train, tests) for seed in seeds]
            rows, times = zip(*(job.result() for job in jobs))
            d = dict(cpu=times)
            for k in ['visible', 'null_visible', 'context_visible', 'visible_margin', 'mean']:
                raw, fixed = np.split(np.array([[r[j][k] for r in rows] for j in range(len(tests))]), 2)
                d[k] = dict(raw=stats(raw), fixed=stats(fixed), delta=stats(fixed-raw))
            report[source] = d
            print(source, d['visible'], flush=True)
    save('context_mass.json', report)


if __name__ == '__main__':
    main()
