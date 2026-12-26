"""Cycle 5. OPENBLAS_NUM_THREADS=1 python -m src.selection"""
import json
import numpy as np
from .mixed import data, inside, keys
from .orders import OrderLayer
from .run import fit, forward, sample, metrics, out, save


def validation(layer, snapshots, pair):
    x, y = pair
    losses = []
    for params in snapshots:
        logits = forward(layer, params, x)[0]
        losses.append((np.logaddexp.reduce(logits, axis=1)-logits[np.arange(len(y)), y]).mean())
    return losses


def panel(seed):
    rows = sample(400, seed)
    images = {}
    safe = np.ones(len(rows), bool)
    for name, d in zip(('base','right','left','down','up'),
                       [(0,0),(1,0),(-1,0),(0,1),(0,-1)], strict=True):
        shifted = rows.copy()
        shifted[:, 2:4] += np.array(d)/7
        safe &= np.array([inside(r) for r in shifted])
        images[name] = data(shifted)
    return images, safe


def main():
    images, safe = panel(13013)
    seen = set().union(*(keys(p) for p in images.values()))
    va, vb = data(sample(100, 2002)), data(sample(100, 9011))
    assert not keys(va) & keys(vb)
    assert not seen & (keys(va) | keys(vb))
    runs = []
    for label, train_seed in [('a',1001), ('b',9010)]:
        train = data(sample(400, train_seed))
        assert not keys(train) & (seen | keys(va) | keys(vb))
        ref = json.loads((out/f'cross_{label}_common.json').read_text())
        for mode, records in ref.items():
            layer = OrderLayer('free', cut=mode=='free_cut')
            for old in records:
                snapshots = []
                _, r = fit(layer, old['seed'], dict(train=train, val=va),
                           shuffle_seed=17001, snapshots=snapshots)
                losses = validation(layer, snapshots, vb)
                epochs = dict(a=r.pop('epoch'), b=int(np.argmin(losses))+1, last=len(snapshots))
                assert epochs[label] == old['epoch']
                for p, q in zip(snapshots[epochs[label]-1], old['weights'], strict=True):
                    np.testing.assert_allclose(p, q, atol=1e-10, rtol=1e-10)
                scores = {}
                for epoch in sorted(set(epochs.values())):
                    params = snapshots[epoch-1]
                    result = dict(weights=[p.tolist() for p in params])
                    for k, (x,y) in images.items():
                        pred = forward(layer, params, x)[0].argmax(1)
                        result[k] = metrics(y[safe], pred[safe])
                        if k == 'base':
                            result['full'] = metrics(y, pred)
                    scores[epoch] = result
                runs.append(dict(r, train=label, mode=mode, seed=old['seed'],
                                 ce_b=losses, epochs=epochs, scores=scores))
    save('selection.json', dict(train=[1001,9010], validation=[2002,9011], shuffle=17001,
                                test=13013, safe=int(safe.sum()), runs=runs))


if __name__ == '__main__':
    main()
