"""OPENBLAS_NUM_THREADS=1 python -m src.compare compare [--reuse-h]"""
import json
import sys
from time import process_time
import numpy as np
from .hierarchy_run import dataset, run, setup
from .hierarchy_inference import compile_forward
from .run import fit, out, metrics, save

cases = {'compare': (45000, (11,22,33)), 'compare_check': (46000, (44,55,66))}


def init(kind, seed):
    rng = np.random.default_rng(seed)
    def affine(n, m):
        return [rng.normal(0, np.sqrt(2/n), (n,m)), np.zeros(m)]
    if kind == 'linear':
        return affine(196,4)
    if kind in ('mlp','mlp2'):
        width = 2 if kind == 'mlp2' else 16
        return affine(196,width) + affine(width,4)
    if kind == 'cnn':
        return affine(9,8) + affine(72,4)
    raise ValueError(kind)


def forward(kind, p, x):
    a = x.reshape(len(x),196)
    if kind == 'cnn':
        a = np.lib.stride_tricks.sliding_window_view(x,(3,3),axis=(1,2)).reshape(-1,9)
    f = a
    h = None
    if kind != 'linear':
        h = np.maximum(0, a @ p[0] + p[1])
        f = h
        if kind == 'cnn':
            f = h.reshape(-1,3,4,3,4,8).mean((2,4)).reshape(-1,72)
    return f @ p[-2] + p[-1], (a,h,f)


def backward(kind, p, x, y):
    z,(a,h,f) = forward(kind,p,x)
    logp = z - np.logaddexp.reduce(z,axis=1,keepdims=True)
    idx = np.arange(len(y)),y
    d = np.exp(logp)
    d[idx] -= 1
    d /= len(y)
    grads = [f.T @ d,d.sum(0)]
    if h is not None:
        dh = d @ p[-2].T
        if kind == 'cnn':
            dh = dh.reshape(-1,3,1,3,1,8)
            dh = np.broadcast_to(dh,(len(y),3,4,3,4,8)).reshape(-1,8)/16
        dh *= h > 0
        grads = [a.T @ dh,dh.sum(0)] + grads
    return -logp[idx].mean(),grads


def evaluate(kind, seed, p, fn, r, images, safe):
    x,y = images['base']
    z = fn(x)
    full = metrics(y,z.argmax(1))
    if 'full' in r:
        assert full == r['full']
    if r['history']:
        assert r['epoch'] == 1+np.argmin(np.array(r['history'])[:,2])
    row = dict(kind=kind, seed=seed, params=sum(w.size for w in p), full=full,
               ce=(np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean(),
               **{k:r[k] for k in ('history','epoch','train_cpu_s')})
    for k,(v,t) in images.items():
        row[k] = metrics(t[safe],fn(v).argmax(1)[safe])
        if k in r:
            assert row[k] == r[k]
    t0 = process_time()
    for _ in range(30):
        fn(x[:100])
    row['us'] = (process_time()-t0)*1e6/3000
    return row


def main(tag, reuse=False):
    base,seeds = cases[tag]
    splits = [base+1,base+2,base+3]
    if not reuse:
        run(tag+'_h',splits,seeds)
    info = json.loads((out/(tag+'_h.json')).read_text())
    ds,images,safe = dataset(splits)
    assert info['splits']==splits and info['safe']==safe.sum()
    records = []
    for r in info['runs']:
        layers = setup(r['depth'],r['seed'])[0]
        p = list(map(np.asarray,r['weights']))
        records.append(evaluate('h'+str(r['depth']),r['seed'],p,compile_forward(layers,p),r,images,safe))
    for kind in ('linear','mlp','cnn'):
        for seed in seeds:
            p,r = fit(kind,seed,ds,initial=init(kind,seed),objective=backward,
                      predict=forward,shuffle_seed=17001,epochs=40)
            records.append(evaluate(kind,seed,p,lambda x: forward(kind,p,x)[0],r,images,safe))
    print(tag,info['safe'])
    for kind in ('linear','mlp','cnn','h1','h2'):
        group = [r for r in records if r['kind']==kind]
        assert [r['seed'] for r in group]==list(seeds)
        a = 100*np.array([[r['full']['acc'],r['base']['acc'],
                          np.mean([r[k]['acc'] for k in ('left','right','up','down')])] for r in group])
        cm = np.sum([r['full']['cm'] for r in group],0)
        print(kind,group[0]['params'],a.mean(0).round(3),a.std(0,ddof=1).round(2),
              np.mean([[r['ce'],r['train_cpu_s'],r['us']] for r in group],0).round(4),
              cm.sum(1)-cm.diagonal(),max(h[-1] for r in group for h in r['history']),
              [r['epoch'] for r in group])
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=info['safe'],runs=records))


if __name__ == '__main__':
    main(sys.argv[1],'--reuse-h' in sys.argv)
