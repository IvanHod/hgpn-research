"""Matched CE training on both kinds of seam. The middle test is mixed."""
import sys
from concurrent.futures import ProcessPoolExecutor
from .level import data,check,save
from .seam_run import run,CASES


def main(name):
    base,start = dict(first=(180011,801),repeat=(180051,804))[name]
    ds = data(base)
    check(ds)
    doc = dict(base=base)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for case in CASES:
            key = case[2] if case[1] else 'single'+str(case[0])
            jobs = [pool.submit(run,case,seed,base,ds) for seed in range(start,start+3)]
            rows = doc[key] = [j.result() for j in jobs]
            for r in rows:
                for old,new in zip(('test','near','tangent'),('gap','mix','bend')):
                    r[new] = r.pop(old)
            print(key,[round(float(r['mix']['acc']),4) for r in rows],flush=True)
    save('level_'+name+'.json',doc)


if __name__=='__main__':
    main(sys.argv[1])
