"""Per-seed paired contrasts. No pooled counts treated as independent trials."""
import numpy as np
from .family93_stroke import STUDY,describe
from .night87_report import stats


def main():
    grouped = {}
    for i in range(2):
        with np.load(STUDY.root/f'stroke_{i}.npz') as saved:
            d = {k:saved[k] for k in ('valid','length','rms')}
            delta = d['rms'][5:]-d['rms'][1:3]
            for row in STUDY.read(f'stroke_{i}.json'):
                key = row['key']
                model,rest = key.split('_',1)
                if model[:-1] not in ('ring','gabor'):
                    continue
                both = d['valid'].copy()
                for name in ('ring','gabor'):
                    both &= saved[f'{name}{model[-1]}_{rest}_pred'][0]==0
                obs = {k:saved[key+'_'+k] for k in ('pred','margin','field','phase')}
                groups = row['groups']
                for label,mask in [('strict',abs(delta)<=.003),('smaller',delta<=0)]:
                    groups[label] = describe(d,obs,both&mask.all(0))
                grouped.setdefault(key.rsplit('_',1)[0],[]).append(groups)
    out = {}
    for key,rows in grouped.items():
        assert len(rows)==6
        out[key] = {}
        for group in rows[0]:
            data = [r[group] for r in rows]
            if not all(data):
                out[key][group] = None
                continue
            result = dict(n=[r['n'] for r in data],distance=stats([r['distance'] for r in data]))
            for k in ('error','rms','margin','field','phase'):
                a,b,c = np.array([r[k] for r in data]).T
                result[k] = [stats(v) for v in (a,b,c,b-a,c-a)]
            result['predictions'] = np.sum([r['predictions'] for r in data],0).tolist()
            out[key][group] = result
    STUDY.write('contrasts.json',out)


if __name__=='__main__':
    main()
