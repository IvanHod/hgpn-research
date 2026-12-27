"""OPENBLAS_NUM_THREADS=1 python -m src.center center [or center_check]"""
import sys
import numpy as np
from .geometry import KINDS, trained, compare, save, inside, sample, render
from .vertex import ANGLES, vertices

CASES = {'center':(60000,(11,22,33)), 'center_check':(61000,(44,55,66))}
HALVES = (.75,.915,1.)
SHIFTS = (-.75,-.4,0,.4,.75)


def panel(seed):
    raw = sample(400,seed)
    rows = raw[raw[:,0]==1]
    q = np.arange(len(rows))%4*np.pi/2
    axis = np.column_stack((np.cos(q),np.sin(q)))
    views = []
    for a in HALVES:
        for angle in ANGLES:
            for shift in SHIFTS:
                r = rows.copy()
                r[:,7] = a
                r[:,1] = q+np.deg2rad(angle)
                r[:,2:4] = shift/7*axis
                views.append(r)
    group = np.stack(views)
    ok = np.array([all(inside(r) for r in g) for g in zip(*group)])
    return group[:,ok].reshape(3,3,5,-1,8),np.flatnonzero(ok)%4


def main(tag):
    base,seeds = CASES[tag]
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    group,quadrant = panel(base+4)
    print(tag,safe.sum(),np.bincount(quadrant),flush=True)
    views = render(group.reshape(-1,8),14)

    def diagnose(fn):
        logits = np.vstack([fn(views[i:i+100]) for i in range(0,len(views),100)])
        pred = logits.argmax(1).reshape(group.shape[:-1])
        return [''.join(map(str,v)) for v in pred.reshape(45,-1)]

    rows = [trained(k,s,ds,images,safe,diagnose) for k in KINDS for s in seeds]
    for k in KINDS:
        g = [r for r in rows if r['kind']==k]
        a = 100*np.array([[r['full']['acc'],np.mean([r[d]['acc'] for d in
                         ('left','right','up','down')])] for r in g])
        cm = np.sum([r['full']['cm'] for r in g],0)
        h = np.array([r['history'] for r in g])
        print(k,a.mean(0).round(3),a.std(0,ddof=1).round(2),
              np.mean([[r['ce'],r['train_cpu_s'],r['us']] for r in g],0).round(4),
              cm.sum(1)-cm.diagonal(),cm[1,0],
              h[:,[0,79],2].mean(0).round(3),round(h[:,:,4].max(),2))
        print('line',((decode(g)==0).mean((0,4))*100).round(1))
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),panel_seed=base+4,
                          angles=ANGLES,shifts=SHIFTS,halves=HALVES,quadrant=quadrant.tolist(),runs=rows))


def decode(g):
    return np.array([[list(v) for v in r['geometry']] for r in g],int).reshape(len(g),3,3,5,-1)


if __name__=='__main__':
    main(sys.argv[1])
