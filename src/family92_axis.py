"""Axis contrasts within a source. No fitting or label-dependent leader choice."""
import sys
import numpy as np
from .family92 import STUDY
from .family91 import evaluate
from .night87_audit import views
from .model import sigmoid

MODES = ('ring','gabor','free','ellipse')


def axes(v):
    return v.reshape(2,2,-1).mean(1).T


def cases(row,ds):
    x,mask,y = ds
    layer,p,z,q,f = evaluate(row,x)
    n,w = q.shape[1:3]
    first,second = z[0].argsort(-1)[:,-2:].T[::-1]
    ix = np.arange(n)
    margin = z[0,ix,first]-z[0,ix,second]
    df = f[0]-layer.features(p[0]).ravel()
    terms = (df*(p[2][:,first]-p[2][:,second]).T).reshape(n,w,-1).sum(-1)
    leader = abs(terms).argmax(1)
    angle = np.pi*(sigmoid(q[0,ix,leader,5])-.5)
    axis = (np.abs(np.sin(angle))>np.abs(np.cos(angle))).astype(int)
    phase = q[:,ix,leader,1]
    change = abs(np.angle(np.exp(1j*(phase[1:]-phase[0]))))
    pred = z.argmax(-1)
    return dict(valid=mask.all(0),truth=y,margin=margin,correct=first==y,
                leader=leader,terms=terms,angle=angle,axis=axis,pred=pred.T,
                phase=axes(change),flip=axes(pred[1:]!=first),
                raster=axes(np.sqrt(np.mean((x[1:]-x[0])**2,-1))))


def contrast(data,keep,axis):
    if not keep.any():
        return None
    i = np.flatnonzero(keep)
    a = axis[i]
    result = dict(n=len(i),margin=data['margin'][i].mean())
    for k in ('phase','flip','raster'):
        v = data[k]
        result[k] = [v[i,a].mean(),v[i,1-a].mean()]
    return result


def summarize(d):
    ok = d['valid'] & d['correct']
    axis = d['axis']
    rx = d['raster'].argmax(1)
    m = d['margin']
    out = {}
    for name,c in [('line',0),('arc',2),('both',None)]:
        keep = ok & (np.isin(d['truth'],[0,2]) if c is None else d['truth']==c)
        out[name] = {k:contrast(d,keep&mask,axis) for k,mask in
                     [('all',True),('agree',axis==rx),('disagree',axis!=rx),
                      ('low',m<.5),('high',m>=.5)]}
        out[name]['by_raster'] = contrast(d,keep,rx)
    return out


def run(i):
    ds = views(STUDY.starts[i],STUDY)
    rows,raw = [],{}
    for a in (0,1):
        for row in STUDY.read(f'runs_{i}_{a}.json'):
            if row['mode'] not in MODES:
                continue
            key = f"{row['mode']}{row['w']}_{a}_{row['seed']}"
            d = cases(row,ds)
            raw.update({key+'_'+k:v for k,v in d.items()})
            rows.append(dict(key=key,groups=summarize(d)))
    np.savez_compressed(STUDY.root/f'axis_{i}.npz',**raw)
    STUDY.write(f'axis_{i}.json',rows)
    for mode in MODES:
        print(i,mode)
        for c in ('line','arc','both'):
            group = [r['groups'][c] for r in rows if r['key'].startswith(mode+'4_0_')]
            print(c, np.round(np.mean([[g['all']['n'],*g['all']['phase'],*g['all']['flip'],
                                         *g['by_raster']['flip']] for g in group],0),4))


if __name__=='__main__':
    for i in map(int,sys.argv[1:]):
        run(i)
