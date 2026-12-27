"""OPENBLAS_NUM_THREADS=1 python -m src.budget budget [or budget_check]"""
import sys
import numpy as np
from . import compare, hierarchy
from .hierarchy_inference import compile_forward
from .run import fit, save

CASES = {'budget': (47000,(11,22,33)), 'budget_check': (48000,(44,55,66))}
KINDS = ('mlp2','mlp','cnn','h1')


def train(kind, seed, ds, images, safe):
    if kind == 'h1':
        layer,p = hierarchy.setup(1,seed)
        model = hierarchy
    else:
        layer,p = kind,compare.init(kind,seed)
        model = compare
    snapshots, times = [], []
    best,info = fit(layer,seed,ds,initial=p,objective=model.backward,predict=model.forward,
                    shuffle_seed=17001,epochs=80,snapshots=snapshots,epoch_cpu=times)
    for end in (40,80):
        history = info['history'][:end]
        i = int(np.argmin(np.array(history)[:,2]))
        q = snapshots[i]
        if end == 80:
            for a,b in zip(q,best,strict=True):
                np.testing.assert_array_equal(a,b)
        def predict(x):
            return model.forward(layer,q,x)[0]
        fn = compile_forward(layer,q) if kind=='h1' else predict
        x,y = ds['val']
        z = fn(x)
        ce = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
        np.testing.assert_allclose(ce,history[i][2],atol=1e-11,rtol=0)
        r = dict(history=history,epoch=i+1,train_cpu_s=times[end-1])
        row = compare.evaluate(kind,seed,q,fn,r,images,safe)
        row['steps'] = end*8
        yield row


def summary(rows):
    for kind in KINDS:
        for steps in (320,640):
            group = [r for r in rows if r['steps']==steps and r['kind']==kind]
            a = 100*np.array([[r['full']['acc'],np.mean([r[k]['acc'] for k in
                                ('left','right','up','down')])] for r in group])
            cm = np.sum([r['full']['cm'] for r in group],0)
            print(kind,steps,a.mean(0).round(3),a.std(0,ddof=1).round(2),
                  np.mean([[r['ce'],r['train_cpu_s'],r['us']] for r in group],0).round(4),
                  cm.sum(1)-cm.diagonal(),cm[1,2]+cm[2,1],
                  round(max(h[-1] for r in group for h in r['history']),2),
                  [r['epoch'] for r in group])


def main(tag):
    base,seeds = CASES[tag]
    splits = [base+1,base+2,base+3]
    ds,images,safe = compare.dataset(splits)
    rows = [row for k in KINDS for seed in seeds for row in train(k,seed,ds,images,safe)]
    print(tag,safe.sum())
    summary(rows)
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),runs=rows))


if __name__ == '__main__':
    main(sys.argv[1])
