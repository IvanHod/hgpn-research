"""Descriptive field measures and inference-only mean replacement."""
from itertools import combinations
import numpy as np
from scipy.optimize import linear_sum_assignment
from .night87 import DEFAULT, model, predictor, MOVES
from .shapes import sample
from .shift85 import raster


def views(seed,study=DEFAULT):
    rows = sample(100,study.bases[(seed-study.first)//3]+1)
    y = rows[:,0].astype(int)
    x,ok = map(np.stack,zip(*(raster(rows,m) for m in MOVES if m==(0,0) or .5 in map(abs,m))))
    return x,ok & ok[0],y


def evaluate(row,x,initial=False):
    layer,p = model(row['w'],row['seed'])
    if not initial:
        p = list(map(np.asarray,row['weights']))
    z,(q,_,f) = predictor(row['mode'])[0](layer,p,x.reshape(-1,25))
    return layer,p,z.reshape(*x.shape[:2],4),q.reshape(*x.shape[:2],row['w'],6),f.reshape(*x.shape[:2],-1)


def rms(a):
    return np.sqrt((a*a).mean())


def cosine(a,b):
    return float(np.sum(a*b)/max(1e-15,np.linalg.norm(a)*np.linalg.norm(b)))


def ce(z,y):
    return (np.logaddexp.reduce(z,1)-z[np.arange(len(y)),y]).mean()


def diagnostics(r,ds,evaluate=evaluate):
    x,ok,y = ds
    layer,p,z,q,f = evaluate(r,x)
    h = layer.fields(q)[0]
    base = layer.fields(p[0])[0]
    centered = h[0]-h[0].mean(0)
    signatures = centered.transpose(1,0,2)
    valid = ok[1:]
    pred = z.argmax(-1)
    assert np.isclose((pred[0]==y).mean(),r['scores']['all0']['acc'])
    assert np.isclose((pred[1:]==y)[valid].mean(),r['scores']['inside0.5']['acc'])
    records = []
    d = q.shape[-1]
    for i,a in enumerate(signatures):
        field = h[0,:,i]
        means = np.stack([field[y==c].mean(0) for c in range(4)])
        halves = [np.stack([field[y==c][k::2].mean(0) for c in range(4)]) for k in range(2)]
        repeat = cosine(*[v-v.mean(0) for v in halves])
        phase = q[:,:,i,1]
        amp = np.linalg.norm(f[:,:,d*i:d*i+2],axis=-1)
        # Replace just the coordinates seen by Linear. No recurrence rerun.
        changed = f.copy()
        sl = slice(i*d,i*d+d)
        changed[:,:,sl] = f[0,:,sl].mean(0)
        alt = changed@p[2]+p[3]
        cost = (pred==y).astype(float)-(alt.argmax(-1)==y)
        records.append(dict(H=i+1,between=rms(means-means.mean(0)),
            within=rms(field-means[y]),repeat=repeat,from_base=rms(field-base[i]),
            field_sd=rms(a),amp_mean=amp[0].mean(),amp_sd=amp[0].std(),
            phase_concentration=abs(np.exp(1j*phase[0]).mean()),
            shift=rms((h[1:,:,i]-field)[valid]),amp_delta=rms((amp[1:]-amp[0])[valid]),
            phase_delta=rms(np.angle(np.exp(1j*(phase[1:]-phase[0])[valid]))),
            mean_drop=cost[0].mean(),shift_drop=cost[1:][valid].mean(),
            class_drop=[cost[0,y==c].mean() for c in range(4)],
            ce_increase=ce(alt[0],y)-ce(z[0],y)))
    pair = [[cosine(a,b) for a in signatures] for b in signatures]
    return dict(seed=r['seed'],w=r['w'],mode=r['mode'],aug=r['aug'],slots=records,
                cosine=pair),signatures,pred


def main(study=DEFAULT):
    read,write = study.read,study.write
    data = [views(s,study) for s in study.starts]
    docs,matches,paired = [],[],[]
    for mode in ['parallel','sequential']:
        for aug in (0,1):
            rows = read(f'{mode}_{aug}.json')
            banks = {}
            preds = {}
            for r in rows:
                seed = r['seed']
                x,ok,y = data[(seed-study.first)//3]
                doc,sig,pred = diagnostics(r,(x,ok,y))
                docs.append(doc)
                banks[seed,r['w']] = sig
                preds[seed,r['w']] = pred
                if r['w']==4:
                    correct = preds[seed,2]==y
                    paired.append(dict(seed=seed,mode=mode,aug=aug,
                        gain=[int((~correct[0]&(pred[0]==y)&(y==c)).sum()) for c in range(4)],
                        loss=[int((correct[0]&(pred[0]!=y)&(y==c)).sum()) for c in range(4)]))
            for start in study.starts:
                for w in (2,4):
                    for i,j in combinations(range(start,start+3),2):
                        a,b = banks[i,w],banks[j,w]
                        c = np.abs([[cosine(u,v) for v in b] for u in a])
                        ix = linear_sum_assignment(-c)
                        matches.append(dict(seeds=[i,j],mode=mode,aug=aug,w=w,
                            matched=c[ix].mean(),same_index=c.diagonal().mean()))
    write('audit.json',dict(models=docs,matching=matches,paired=paired))


if __name__=='__main__':
    main()
