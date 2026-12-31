"""Swap only the brightness of two candidate targets, leaving shapes unchanged."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .trace_mass import normalize,panels,seeds,save,stats
from .trace_blank import model,compare,bank,prepare,s


def swap(x,h):
    y = x.copy()
    masses = x[:,h].sum(1,keepdims=True)
    y[:,h] *= masses[np.arange(len(x))^1]/masses
    return y


def run(source,seed,batches):
    layers,p = model(source,seed)
    blank = s.project(bank(layers,p,np.zeros((1,4,49))),np.eye(49))[0]
    rows = []
    for x in batches:
        b = bank(layers,p,x)
        op = s.project(b,np.eye(49))[0]
        scores = []
        for h in range(4):
            g = prepare(layers,p,b,h)[1][1]
            alt = bank(layers,p,swap(x,h))
            np.testing.assert_array_equal(np.delete(alt,h,1),np.delete(b,h,1))
            changed = op.copy()
            changed[:,h] = s.project(alt[:,h],np.eye(49))[0]
            pair = []
            for operator in (op,changed):
                gap = compare(operator,blank,g,h)['delta_norm']
                pair.append((gap>1e-12)+.5*(np.abs(gap)<=1e-12))
            scores.append(pair)
        rows.append(np.stack(scores,axis=-1))
    return np.array(rows)


if __name__=='__main__':
    batches = [normalize(x,True) for i in (166005,166006)
               for label,name,x in panels(i,128) if name=='matched']
    result = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for source in ('AC','AD','init'):
            jobs = [pool.submit(run,source,seed,batches) for seed in seeds]
            data = np.stack([job.result() for job in jobs],axis=1)
            for i,name in enumerate(['line','arc']):
                orig,alt = data[i::2,:,0],data[i::2,:,1]
                print(source,name,orig.mean(),alt.mean(),(orig!=alt).mean(),flush=True)
                result[source+'_'+name] = dict(original=stats(orig),swapped=stats(alt),
                    difference=stats(alt-orig),changed=stats(orig!=alt))
    save('trace_swap.json',result)
