"""Paired distal permutations on fresh families, frozen HGPN weights."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .level import panel,check
from .seam_check import halves,probe,setup,CASES,read,save,metrics,extract


def describe(m,layers,p,x,geo):
    def passes(a):
        scores,steps,heads = [],[],[]
        for block in np.split(a,len(a)//20):
            logits,c = m.forward(layers,p,block)
            scores.append(c[8])
            steps.append(c[1].reshape(len(block),-1))
            heads.append(logits[:,1]-logits[:,0])
        return np.concatenate(scores),np.concatenate(steps),np.concatenate(heads)
    score,step,head = passes(x)
    a,b = halves(x)
    blank = step-passes(a)[1]-passes(b)[1]+passes(0*x[:20])[1][:1]
    result = dict(score=score,step=step,head=head)
    if geo:
        result['blank'] = blank
        result['perm'] = extract(layers,p,x)['res_step']
    else:
        assert abs(blank).max()<1e-10
    return result


def run(row,case,ds):
    t = process_time()
    m,layers,_,_ = setup(case,row['seed'])
    p = list(map(np.asarray,row['weights']))
    feat = {k:describe(m,layers,p,x,case==CASES[0]) for k,(x,_) in ds.items()}
    result = dict(seed=row['seed'])
    for k,u in feat['train'].items():
        entry = result[k] = {}
        for name in ['clean','moved']:
            x,y = ds[name]
            v = feat[name][k]
            if k=='head':
                z = v
            else:
                center = u.mean(0)
                z = probe(u-center,2*ds['train'][1]-1,v-center)
                z[abs(z)<1e-10] = 0
            if case==CASES[1] and k!='head':
                assert not z.any()
            r = entry[name] = metrics(np.column_stack((-z,z))/2,y)
            good = ((z>0)==y).reshape(-1,4)
            r.update(gap=good[::2].mean(),bend=good[1::2].mean())
            if name=='clean':
                prev = good
            else:
                r.update(lost=(prev&~good).mean(),gained=(good&~prev).mean())
    result['cpu'] = process_time()-t
    return result


if __name__=='__main__':
    doc = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for tag,seed in [('first',180091),('repeat',180101)]:
            z = read('level_'+tag)
            ds = dict(train=panel(z['base'],100,'mix'),clean=panel(seed,100,'mix'),
                      moved=panel(seed,100,'mix',True))
            r = doc[tag] = dict(seed=seed)
            for name in ('clean','moved'):
                r[name] = check(dict(train=ds['train'],test=ds[name]))['test']
            for case in CASES[:2]:
                jobs = [pool.submit(run,v,case,ds) for v in z[case[2]]]
                r[case[2]] = [job.result() for job in jobs]
    save('level_probe.json',doc)
