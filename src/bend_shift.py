"""Equal 64-pair readout budgets. Test each placement against both fits."""
from time import process_time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .bend_run import diffs, dataset, fixed_area, probe, hit, interval, read, save, s

IDS = list(range(171041,171046))


def run(row,x,y):
    start = process_time()
    layers = s.setup(row['seed'], True, False)[0]
    values = diffs(layers,list(map(np.asarray,row['weights'])),x)
    out = {}
    for k in ('pixel','B','ridge','score','G','head_input'):
        d = values[k]
        test = d[1:].reshape(-1,d.shape[-1])
        out[k] = np.stack([hit(probe(a,y[0],test).reshape(4,2,64),y[1:,None,:])
                           for a in d[0]])
    return out, process_time()-start


def main():
    raw,y = map(np.stack,zip(*(dataset(64,i) for i in IDS)))
    x = fixed_area(raw,171050)
    assert len({a.tobytes() for a in x.reshape(-1,196)}) == 1280
    rows = read('visible_geo_unit')['runs']
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run,r,x,y) for r in rows]
        runs,times = zip(*(j.result() for j in jobs))
    report = dict(ids=IDS,cpu=times,seeds=[r['seed'] for r in rows])
    gains = {}
    for k in runs[0]:
        # seed, train position, panel, test position, pair
        a = np.stack([r[k] for r in runs])
        gain = ((a[:,0,:,0]-a[:,1,:,0])+(a[:,1,:,1]-a[:,0,:,1]))/2
        gains[k] = gain
        report[k] = dict(matrix=a.mean((0,2,4)).tolist(), by_seed=a.mean((2,4)).tolist(),
                         advantage=gain.mean(), ci=interval(gain))
        print(k,np.round(report[k]['matrix'],4),gain.mean(),report[k]['ci'])
    for k in ['pixel','ridge']:
        delta = gains['G']-gains[k]
        report['G-'+k] = dict(mean=delta.mean(),ci=interval(delta))
        print(k,report['G-'+k])
    save('bend_shift.json',report)


if __name__ == '__main__':
    main()
