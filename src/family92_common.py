"""Identical correct sources for ring+ and Gabor. Aggregate per seed first."""
import numpy as np
from .family92 import STUDY
from .family92_axis import summarize
from .night87_report import stats


def subset(archive,key):
    return {k[len(key):]:archive[k] for k in archive.files if k.startswith(key)}


def main():
    groups = {}
    for i,start in enumerate(STUDY.starts):
        with np.load(STUDY.root/f'axis_{i}.npz') as archive:
            for seed in range(start,start+3):
                for w in (2,4):
                    for a in (0,1):
                        names = [f'{mode}{w}_{a}' for mode in ('ring','gabor')]
                        banks = [subset(archive,f'{k}_{seed}_') for k in names]
                        common = banks[0]['correct'] & banks[1]['correct']
                        for k,d in zip(names,banks):
                            d['correct'] = common
                            groups.setdefault(k,[]).append(summarize(d))
    result = {}
    for key,rows in groups.items():
        doc = result[key] = {}
        for c in ('line','arc','both'):
            doc[c] = {}
            for name in rows[0][c]:
                data = [r[c][name] for r in rows]
                if any(d is None for d in data):
                    doc[c][name] = None
                    continue
                rec = dict(n=[d['n'] for d in data])
                for m in ('phase','flip','raster'):
                    x,y = np.array([d[m] for d in data]).T
                    rec[m] = dict(near=stats(x),far=stats(y),delta=stats(x-y))
                doc[c][name] = rec
    STUDY.write('common.json',result)


if __name__=='__main__':
    main()
