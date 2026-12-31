"""OPENBLAS_NUM_THREADS=1 python -m src.rank_probe"""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .bend_rank import matched, connected
from .bend_check import ordinary
from .bend_run import probe, hit, interval, read, save, s


def controls(seed, g):
    rng = np.random.default_rng(seed+172000)
    random = rng.normal(size=(4,49,48))
    random /= np.linalg.norm(random,axis=1,keepdims=True)
    random[:,:,:32] *= np.linalg.norm(g,axis=1,keepdims=True)
    return random, rng.permutation(49)


def fit(op,g):
    return ((op@g)*g).sum(-2)/((g*g).sum(-2)+s.EPS)


def update(b,g,jac,p):
    _,dg,_ = s.fit_score(b,g,True)
    gradient = np.einsum('btpo,dtpo->bod',dg,jac)
    return p[2]+4*s.sigmoid(p[3])*gradient


def features(layers,p,init,x,seed):
    logits,cache = s.forward(layers,p,x)
    _,z,_,b,_,_,g,jac,_,_,_,_ = cache
    op = s.project(b,np.eye(49))[0]
    initial = s.restrict(layers[1].fields(init[2])[0])
    post = s.restrict(layers[1].fields(z)[0])
    random,perm = controls(seed,g)
    rand = fit(op,random)
    return dict(pixel=x, full=op, random128=rand[...,:32], random192=rand,
                initial=fit(op,initial), learned=fit(op,g), shuffled=fit(op,g[:,perm]),
                adapted=fit(op,post), post_shuffle=fit(op,post[:,:,perm]),
                G=z, G_shuffle=update(b,g[:,perm],jac[:,:,perm],p),
                head=logits[:,2]-logits[:,1])


def run(row,x,y):
    start = process_time()
    seed = row['seed']
    layers,init = s.setup(seed,True,False)
    p = list(map(np.asarray,row['weights']))
    diffs = {}
    for batch in np.split(x.reshape(-1,14,14),40):
        for k,v in features(layers,p,init,batch,seed).items():
            a = v.reshape(16,2,-1)
            diffs.setdefault(k,[]).append(a[:,0]-a[:,1])
    results = {}
    for k,items in diffs.items():
        d = np.concatenate(items)
        pred = d[128:,0] if k=='head' else probe(d[:128],y[0],d[128:])
        results[k] = hit(pred.reshape(4,128),y[1:])
    return results,process_time()-start


def summarize(runs,paired):
    data = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
    for left,right in [('learned','random128'),('learned','initial'),('learned','shuffled'),
                       ('adapted','learned'),('adapted','post_shuffle'),('G','random192'),
                       ('G','G_shuffle'),('random192','full')]:
        data[left+'-'+right] = data[left]-data[right]
    report = {}
    for k,v in data.items():
        locations = None
        if paired:
            a = v.reshape(6,4,2,64)
            locations = a.mean((0,1,3)).tolist()
            v = a.mean(2)
        report[k] = dict(mean=v.mean(),ci=interval(v),by_seed=v.mean((1,2)).tolist(),
                         by_panel=v.mean((0,2)).tolist(),locations=locations)
        print(k, round(v.mean(),4), np.round(report[k]['ci'],4),flush=True)
    return report


def main():
    rows = read('visible_geo_unit')['runs']
    doc = dict(seeds=[r['seed'] for r in rows])
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,base,make in [('rank',172011,matched),('ordinary',172021,ordinary)]:
            x,y = map(np.stack,zip(*(make(i) for i in range(base,base+5))))
            assert len({a.tobytes() for a in x.reshape(-1,196)}) == 1280
            jobs = [pool.submit(run,row,x,y) for row in rows]
            results,times = zip(*(j.result() for j in jobs))
            print(name,flush=True)
            doc[name] = dict(base=base,cpu=times,connected=connected(x).mean(),
                             metrics=summarize(results,name=='rank'))
            save('rank_probe.json',doc)


if __name__=='__main__':
    main()
