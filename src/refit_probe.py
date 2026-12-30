"""Score held-out tile arrangements without providing the generating template."""
import itertools
import numpy as np
from . import subspace as s,refit
from .shapes import sample,render
from .tiles import split


def trials():
    rows = sample(32,163000)
    for label in [0,2]:
        count = 0
        for x in render(rows[rows[:,0]==label],14):
            tiles = split(x[None])[0]
            if len(np.unique(tiles,axis=0))<4:
                continue
            pieces = tiles[np.array(list(itertools.permutations(range(4))))]
            images = pieces.reshape(24,2,2,7,7).transpose(0,1,3,2,4).reshape(24,14,14)
            np.testing.assert_array_equal(images[0],x)
            np.testing.assert_array_equal(split(images),pieces)
            yield label,images
            count += 1
            if count==16:
                break
        assert count==16


def state(layers,p,x,two):
    if two:
        logits,(init,_,_,_,mid,_,_,_,q,_) = refit.forward(layers,p,x)
        b,start = init[1],init[6]
    else:
        logits,(_,q,_,b,_,_,_,_,start,*_) = s.forward(layers,p,x)
        mid = start
    g = s.restrict(layers[1].fields(q)[0])
    end = s.fit_score(b,g,True)[0]
    return logits,q,start,mid,end


def composition(layers,p,two,examples):
    rows = []
    for label,x in examples:
        _,_,start,_,end = state(layers,p,x,two)
        row = dict(label=label)
        for key,values in [('start',start),('end',end)]:
            scores = values.mean(1)
            diff = scores[0]-scores[1:]
            row[key] = dict(scores=scores.tolist(),gap=diff.mean(),
                            win=(diff>0).mean(),top=bool(diff.min()>0))
        rows.append(row)
    return rows


def ablate(layers,p,q,reference,y):
    # Frozen head. Replace either the direction or the length of each
    # six-coordinate update using an independent validation reference.
    d = q-p[2]
    ref = reference-p[2]
    def norm(v):
        return np.linalg.norm(v,axis=-1,keepdims=True)
    def unit(v):
        return v/np.maximum(norm(v),1e-12)
    variants = dict(direction=unit(d)*norm(ref).mean(0),length=norm(d)*unit(ref.mean(0)))
    result = {}
    for key,v in variants.items():
        f = layers[1].features(p[2]+v).reshape(len(y),-1)
        z = f@p[-2]+p[-1]
        ce = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
        result[key] = dict(acc=(z.argmax(1)==y).mean(),ce=ce)
    return result


if __name__=='__main__':
    from .run import save
    from .span_run import seeds
    examples = list(trials())
    rows = []
    for seed in seeds:
        layers,p = s.setup(seed,True,False)
        for two in (False,True):
            rows.append(dict(seed=seed,two=two,trials=composition(layers,p,two,examples)))
    save('refit_init.json',rows)
