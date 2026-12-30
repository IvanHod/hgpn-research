"""OPENBLAS_NUM_THREADS=1 python -m src.refit_run base|one|repeat|AC|AD."""
import sys
from concurrent.futures import ProcessPoolExecutor
from . import subspace as s,compare,interact_run
from .span_run import seeds,controls,train
from .run import fit,save


def double(seed,ds):
    from . import refit
    layers,p = s.setup(seed,True,False)
    return fit(layers,seed,ds,initial=p,objective=refit.backward,predict=refit.forward,
               shuffle_seed=17001,epochs=40,lr=.025)


def main(tag):
    name = 'refit_'+tag
    if tag=='base':
        interact_run.CASES[name] = (103000,seeds)
        return interact_run.main(name,controls)
    one = tag in ('one','repeat')
    base = 102000 if tag in ('AC','repeat') else 103000
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    if one:
        fn = s.forward
    else:
        from .refit import forward as fn
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(train,'geo_unit',seed,ds) if one else pool.submit(double,seed,ds)
                for seed in seeds]
        for seed,job in zip(seeds,jobs):
            p,r = job.result()
            layers = s.setup(seed,True,False)[0]
            row = compare.evaluate('geo_unit' if one else 'two',seed,p,
                                   lambda x:fn(layers,p,x)[0],r,images,safe)
            row.update(width=8,outputs=32,weights=[a.tolist() for a in p])
            rows.append(row)
            print(tag,seed,row['full']['acc'],row['ce'],row['train_cpu_s'],flush=True)
    save(name+'.json',dict(splits=splits,safe=int(safe.sum()),shuffle=17001,runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
