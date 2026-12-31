"""Cycle 70. Fixed visible winner before/after CE; no test-time tuning."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .span_run import controls, s, compare
from . import interactions
from .run import fit, metrics, save
from .width_report import mac

SEEDS = tuple(range(701, 707))
SPLITS = [170001, 170002, 170003]


def train(case, seed, ds, test):
    w, o, kind = case
    span = kind == 'geo_unit'
    m = s if span else interactions
    layers, initial = s.setup(seed, True, False) if span else m.setup(seed, *case)
    p, report = fit(layers, seed, ds, initial=initial, objective=m.backward, predict=m.forward,
                    shuffle_seed=17001, epochs=40, lr=.025)
    x, y = test
    start = process_time()
    z = np.concatenate([m.forward(layers, p, a)[0] for a in np.split(x, 16)])
    report.update(us=(process_time()-start)*1e6/len(x), seed=seed,
                  params=sum(v.size for v in p), full=metrics(y, z.argmax(1)),
                  ce=(np.logaddexp.reduce(z, axis=1)-z[np.arange(len(y)), y]).mean(),
                  mac=166976 if span else mac(w,o,kind)+22*4*w*o*(kind=='dualchange'))
    if span:
        report['weights'] = [v.tolist() for v in p]
    return report


if __name__ == '__main__':
    ds, images, _ = compare.dataset(SPLITS)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {}
        for case in [(8, 32, 'geo_unit'), *controls]:
            key = case[2] if case[1] else 'single'+str(case[0])
            jobs[key] = [pool.submit(train, case, seed, ds, images['base']) for seed in SEEDS]
        for key, group in jobs.items():
            rows = [job.result() for job in group]
            save('visible_'+key+'.json', dict(splits=SPLITS, runs=rows))
            print(key, np.mean([r['full']['acc'] for r in rows]), flush=True)
