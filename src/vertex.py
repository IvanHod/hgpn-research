"""OPENBLAS_NUM_THREADS=1 python -m src.vertex vertex [or vertex_check]"""
import sys
import numpy as np
from .geometry import KINDS, trained, compare, save, inside, sample, render

CASES = {'vertex':(58000,(11,22,33)), 'vertex_check':(59000,(44,55,66))}
ANGLES = (-12,0,12)
OFFSETS = (-.4,0,.4)


def vertices(rows):
    b = .5*rows[...,4]/np.tan(rows[...,7])
    t = rows[...,1]
    return rows[...,2:4]+np.stack((b*np.sin(t),-b*np.cos(t)),axis=-1)


def panel(seed):
    raw = sample(400,seed)
    rows = raw[raw[:,0]==1].copy()
    rows[:,7] = .915
    # Assign successive shapes to four cardinal orientations.
    q = np.arange(len(rows))%4*np.pi/2
    b = .5*rows[:,4]/np.tan(rows[:,7])
    views = []
    for angle in ANGLES:
        for shift in OFFSETS:
            r = rows.copy()
            r[:,1] = q+np.deg2rad(angle)
            target = np.column_stack((shift/7*np.cos(q)+b*np.sin(q),
                                      shift/7*np.sin(q)-b*np.cos(q)))
            r[:,2:4] += target-vertices(r)
            views.append(r)
    group = np.stack(views)
    assert np.max(abs(group[:,:,2:4]))<=.12
    ok = np.array([all(inside(r) for r in g) for g in zip(*group)])
    return group[:,ok],np.flatnonzero(ok)%4


def main(tag):
    base,seeds = CASES[tag]
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    group,quadrant = panel(base+4)
    views = render(group.reshape(-1,8),14)

    def diagnose(fn):
        logits = np.vstack([fn(v) for v in np.array_split(views,40)])
        return logits.argmax(1).reshape(3,3,-1).tolist()

    rows = [trained(k,s,ds,images,safe,diagnose) for k in KINDS for s in seeds]
    print(tag,safe.sum(),np.bincount(quadrant))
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
        pred = np.array([r['geometry'] for r in g])
        print('line',((pred==0).mean((0,3))*100).round(2))
        print('error',((pred!=1).mean((0,3))*100).round(2))
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),panel_seed=base+4,
                          angles=ANGLES,offsets=OFFSETS,quadrant=quadrant.tolist(),runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
