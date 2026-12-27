"""OPENBLAS_NUM_THREADS=1 python -m src.channel_audit channels 41004"""
import json
import sys
from time import process_time
import numpy as np
from .hierarchy_inference import compile_forward
from .hierarchy import channels,setup,forward
from .run import out,save,sample,render
from .mixed import inside


def boundaries(seed):
    rows = sample(60,seed)
    rows[:,4:6] *= .39
    for axis in (2,3):
        views = []
        for center in (-4/7,0,4/7):
            for side in (-1,1):
                v = rows.copy()
                v[:,2:4] = -.5
                v[:,axis] = center+side/28
                views.append(v)
        valid = np.array([all(inside(r) for r in group) for group in zip(*views)])
        x = np.stack([render(v[valid],14) for v in views])
        dx = np.linalg.norm((x[1::2]-x[::2]).reshape(3,valid.sum(),-1),axis=-1)
        np.testing.assert_allclose(dx,np.tile(dx[1],(3,1)),atol=1e-10)
        yield x,rows[valid,0]


def audit(tag,seed):
    info = json.loads((out/(tag+'.json')).read_text())
    panels = list(boundaries(seed))
    rows = sample(200,info['splits'][2])
    x,y = render(rows,14),rows[:,0]
    records = []
    print(tag,info['safe'],[len(y) for _,y in panels])
    for learned in dict.fromkeys(r["learned"] for r in info["runs"]):
        runs = sorted([r for r in info['runs'] if r['learned']==learned],key=lambda r:r['seed'])
        for r in runs:
            assert r['epoch']==1+np.argmin([h[2] for h in r['history']])
            for k in ('full','base','right','left','down','up'):
                cm = np.array(r[k]['cm'])
                assert cm.sum()==(800 if k=='full' else info['safe'])
                assert cm.trace()/cm.sum()==r[k]['acc']
            layers = setup(2,r['seed'])[0]
            p = list(map(np.asarray,r['weights']))
            fn = compile_forward(layers,p)
            logits = fn(x)
            np.testing.assert_allclose(logits,forward(layers,p,x)[0],rtol=0,atol=1e-10)
            assert (logits.argmax(1)==y).mean()==r['full']['acc']
            t = process_time()
            for _ in range(30):
                fn(x[:100])
            us = (process_time()-t)*1e6/3000
            weights = channels(p[4]) if learned else np.full(4,.25)
            uniform = p[:4]+p[-2:]
            reset = (compile_forward(layers,uniform)(x).argmax(1)==y).mean()
            edge = []
            for views,labels in panels:
                z = fn(views.reshape(-1,14,14)).reshape(6,-1,4)
                pred = z.argmax(-1)
                edge.append(dict(flip=(pred[1::2]!=pred[::2]).mean(1).tolist(),
                                 acc=(pred==labels).mean(1).tolist()))
            records.append(dict(learned=learned,seed=r['seed'],us=us,weights=weights.tolist(),
                                reset=reset,edge=edge))
        group = records[-len(runs):]
        a = 100*np.array([[r[k]['acc'] for k in ('full','right','left','down','up')] for r in runs])
        s = np.column_stack((a[:,0],a[:,1:].mean(1)))
        cm = np.sum([r['full']['cm'] for r in runs],0)
        print(learned,s.mean(0).round(2),s.std(0,ddof=1).round(2),cm.sum(1)-cm.diagonal(),
              np.mean([[r['ce'],r['train_cpu_s'],g['us'],g['reset']] for r,g in zip(runs,group)],0).round(4),
              'grad',max(h[-1] for r in runs for h in r['history']),[r['epoch'] for r in runs])
        flips = np.array([[e['flip'] for e in g['edge']] for g in group]).mean((0,1))*100
        print('flip',flips[[0,2]].mean(),flips[1])
        if learned:
            print((s-ref).round(2),np.array([g['weights'] for g in group]).round(3))
        else:
            ref = s
    save(tag+'_audit.json',dict(edge_seed=seed,records=records))


if __name__=='__main__':
    audit(sys.argv[1],int(sys.argv[2]))
