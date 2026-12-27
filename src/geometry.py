"""OPENBLAS_NUM_THREADS=1 python -m src.geometry geometry [or geometry_check]"""
import sys
import numpy as np
from .prototypes import trained, compare, save
from .shapes import sample,render
from .mixed import inside

CASES = {'geometry':(56000,(11,22,33)), 'geometry_check':(57000,(44,55,66))}
KINDS = ('linear','cnn','h1')


def counts(rows,pred):
    # True class, stroke bin, shape bin, predicted class.
    c = rows[:,0].astype(int)
    use = (c==1)|(c==2)
    result = np.zeros((2,2,2,4),int)
    np.add.at(result,(c[use]-1,(rows[use,5]>=.29).astype(int),
                      (rows[use,7]>=.8).astype(int),pred[use]),1)
    return result


def panel(seed):
    rows = sample(200,seed)
    rows = rows[np.isin(rows[:,0],[1,2])]
    group = np.tile(rows,(4,1,1))
    group[:,:,5] = np.array([.255,.255,.325,.325])[:,None]
    group[:,:,7] = np.array([.685,.915,.685,.915])[:,None]
    ok = np.array([all(inside(r) for r in views) for views in zip(*group)])
    return group[:,ok]


def main(tag):
    base,seeds = CASES[tag]
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    raw = sample(200,splits[2])
    np.testing.assert_array_equal(render(raw,14),images['base'][0])
    group = panel(base+4)
    flat = group.reshape(-1,8)
    views = render(flat,14)

    def diagnose(fn):
        pred = fn(views).argmax(1)
        return dict(test=counts(raw,fn(images['base'][0]).argmax(1)).tolist(),
                    panel=counts(flat,pred).tolist(),paired=pred.reshape(4,-1).tolist())

    rows = [trained(k,s,ds,images,safe,diagnose) for k in KINDS for s in seeds]
    for r in rows:
        np.testing.assert_array_equal(np.sum(r['geometry']['test'],axis=(1,2)),r['full']['cm'][1:3])
    print(tag,safe.sum())
    for k in KINDS:
        g = [r for r in rows if r['kind']==k]
        a = 100*np.array([[r['full']['acc'],np.mean([r[d]['acc'] for d in
                         ('left','right','up','down')])] for r in g])
        cm = np.sum([r['full']['cm'] for r in g],0)
        h = np.array([r['history'] for r in g])
        print(k,a.mean(0).round(3),a.std(0,ddof=1).round(2),
              np.mean([[r['ce'],r['train_cpu_s'],r['us']] for r in g],0).round(4),
              cm.sum(1)-cm.diagonal(),cm[1,2],cm[2,1],
              h[:,[0,79],2].mean(0).round(3),round(h[:,:,4].max(),2))
        for name in ('test','panel'):
            table = np.sum([r['geometry'][name] for r in g],0)
            n = table.sum(-1)
            err = table[[0,1],:,:,[2,1]]
            print(name,(100*err/n).round(1).tolist(),(n//3).tolist() if k=='linear' else '')
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),panel_seed=base+4,
                          labels=group[0,:,0].astype(int).tolist(),runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
