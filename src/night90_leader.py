"""Fixed-norm 5x5 translation and inference-only feature interventions."""
import numpy as np
from .night90 import STUDY
from .night89_energy import classify,variants
from .night88_pairs import pairs,logits
from .night87_audit import evaluate

TESTS = (190111,190151)


def panel(seed):
    x,valid,*_ = pairs(seed)
    ids = np.flatnonzero(valid.all(0))
    x = x[:,ids]
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    fixed = x*(norm.min((0,2),keepdims=True)/norm)
    return ids,dict(raw=x,local=variants(x)['equal'],fixed=fixed)


def mean(x):
    return float(x.mean()) if x.size else None


def within(switch,flip):
    # Each source pair has equal weight irrespective of its number of switches.
    n = switch.sum(0)
    eligible = (n>0)&(n<len(switch))
    a,b = switch[:,eligible],flip[:,eligible]
    diff = ((a*b).sum(0)/a.sum(0))-((~a*b).sum(0)/(~a).sum(0))
    return dict(n_mixed=int(eligible.sum()),within=mean(diff),
                switch=switch.mean(),flip_switch=mean(flip[switch]),
                flip_stable=mean(flip[~switch]),
                counts=np.bincount((2*switch+flip).ravel(),minlength=4).tolist())


def decompose(row,x):
    w = row['w']
    layer,p,z,q,f = evaluate(row,x.reshape(len(x),-1,25))
    f = f.reshape(*x.shape[:-1],w,6)
    z = z.reshape(*x.shape[:-1],4)
    terms = np.einsum('...hi,hij->...hj',f,p[2].reshape(w,6,4))
    np.testing.assert_allclose(terms.sum(-2)+p[3],z,atol=1e-12)
    gap = np.diff(terms[...,2]-terms[...,1],axis=2)[:,:,0]
    leader = np.abs(gap).argmax(-1)
    # Restore one slot's six coordinates separately for each member of the pair.
    restored = z[1:,:,:,None,:]+(terms[0]-terms[1:])
    return z,gap,leader,restored


def diagnose(row,x):
    if row['mode'] in ('cnn','linear'):
        z = logits(row,x)[0]
    else:
        z,gap,leader,restored = decompose(row,x)
    scores = classify(z)
    pred = z.argmax(-1)
    flip = (pred[1:]!=pred[0]).any(-1)
    both = scores['both']
    lost = both[0]&~both[1:]
    doc = dict(n=x.shape[1],flip=flip.mean(),lost=int(lost.sum()))
    for k in ('rank','binary','both','blocked'):
        doc[k] = [scores[k][0].mean(),scores[k][1:].mean()]
    if row['mode'] not in ('cnn','linear'):
        change = leader[1:]!=leader[0]
        doc.update(within(change,flip))
        correct = (restored.argmax(-1)==np.array([1,2])[:,None]).all(2)
        selected = np.take_along_axis(correct,leader[0][None,:,None],axis=-1)[...,0]
        doc.update(repair_leader=mean(selected[lost]),repair_random=mean(correct[lost]),
                   both_restore=selected.mean(),both_random=correct.mean(),
                   harm=mean(~selected[both[1:]]),harm_random=mean(~correct[both[1:]]),
                   leadership=np.bincount(leader[0],minlength=row['w']).tolist(),
                   gap_sign_flip=(gap[1:]*gap[0]<0).mean((0,1)).tolist())
    return doc


def main():
    panels = [panel(s) for s in TESTS]
    results = []
    for mode in ('parallel','sequential','controls'):
        for aug in (0,1):
            for row in STUDY.read(f'{mode}_{aug}.json'):
                record = {k:row[k] for k in ('w','mode','seed','aug')}
                record['panels'] = [{k:diagnose(row,x) for k,x in inputs.items()}
                                    for _,inputs in panels]
                results.append(record)
    STUDY.write('leader.json',dict(ids=[ids.tolist() for ids,_ in panels],rows=results))


if __name__=='__main__':
    main()
