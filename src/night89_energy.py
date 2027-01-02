"""Paired interventions on test inputs only. No retraining or logit adjustment."""
import numpy as np
from .night89 import STUDY
from .night88_pairs import pairs,logits,rank_score

TESTS = (189111,189151)


def variants(x):
    energy = (x*x).sum(-1,keepdims=True)
    assert energy.min()>0
    target = energy.min(-2,keepdims=True)
    return dict(raw=x,common=x*np.sqrt(target/energy.mean(-2,keepdims=True)),
                equal=x*np.sqrt(target/energy))


def classify(z):
    d = z[...,2]-z[...,1]
    gap = d[...,1]-d[...,0]
    binary = (d[...,0]<0)&(d[...,1]>0)
    pred = z.argmax(-1)
    both = (pred==[1,2]).all(-1)
    line = (pred==0).any(-1)
    cross = (pred==3).any(-1)
    return dict(rank=rank_score(gap),binary=binary,both=both,blocked=binary&~both,
                line_only=binary&line&~cross,cross_only=binary&cross&~line,
                mixed=binary&line&cross,angle_ok=pred[...,0]==1,arc_ok=pred[...,1]==2)


def summarize(z,h,keep):
    a = z[keep]
    fields = classify(a)
    assert np.all(fields['blocked']==(fields['line_only']|fields['cross_only']|fields['mixed']))
    result = {k:v.mean() for k,v in fields.items()}
    result['n'] = len(a)
    result['counts'] = [np.bincount(a[:,i].argmax(-1),minlength=4).tolist() for i in (0,1)]
    if h is not None:
        parts = np.diff(h[keep],axis=1)[:,0]
        gap = parts.sum(-1)
        result['rank_drop'] = (rank_score(gap[:,None])-rank_score(gap[:,None]-parts)).mean(0).tolist()
    return result


def contrast(first,second,keep):
    f,h = first
    g,j = second
    a,b = classify(f[keep]),classify(g[keep])
    d = {k:dict(gain=(~a[k]&b[k]).mean(),loss=(a[k]&~b[k]).mean())
         for k in ('binary','both')}
    if h is not None:
        u,v = [np.diff(m[keep],axis=1)[:,0] for m in (h,j)]
        d['sign_flip'] = (u*v<0).mean(0).tolist()
        d['rms_change'] = np.sqrt(((u-v)**2).mean(0)).tolist()
        d['dominant_change'] = (abs(u).argmax(-1)!=abs(v).argmax(-1)).mean()
    return d


def analyze(row,data):
    x,valid = data
    output = {k:logits(row,v) for k,v in variants(x).items()}
    doc = {}
    for k,(z,h) in output.items():
        repeated = np.broadcast_to(z[0],z.shape)
        repeat_h = None if h is None else np.broadcast_to(h[0],h.shape)
        shifted = valid.copy()
        shifted[0] = False
        original = valid.copy()
        original[1:] = False
        doc[k] = dict(original=summarize(z,h,original),
                      before=summarize(repeated,repeat_h,shifted),
                      shifted=summarize(z,h,shifted),
                      shift_effect=contrast((repeated,repeat_h),(z,h),shifted))
    doc['common_to_equal'] = contrast(output['common'],output['equal'],original)
    return doc


def main():
    panels = [pairs(seed)[:2] for seed in TESTS]
    records = []
    for mode in ('parallel','controls','sequential'):
        for aug in (0,1):
            for row in STUDY.read(f'{mode}_{aug}.json'):
                r = {k:row[k] for k in ('seed','w','mode','aug')}
                r['panels'] = [analyze(row,p) for p in panels]
                records.append(r)
    STUDY.write('energy.json',records)


if __name__=='__main__':
    main()
