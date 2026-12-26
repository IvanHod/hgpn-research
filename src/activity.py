"""Probe frozen epoch-40 models. OPENBLAS_NUM_THREADS=1 python -m src.activity"""
import json
import numpy as np
from .selection import OrderLayer, forward, data, sample, keys, metrics, save, out


def probe(layer, params, pair, blank):
    x, y = pair
    logits, (q, _, f) = forward(layer, params, x)
    full = metrics(y, logits.argmax(1))
    effects = []
    for j in range(4):
        masked = f.copy()
        sl = slice(5*j, 5*j+5)
        masked[:,sl] = blank[:,sl]
        pred = (masked @ params[2]+params[3]).argmax(1)
        effects.append(metrics(y, pred))
    drops = np.array(full['recall'])-np.array([m['recall'] for m in effects])
    return dict(full=full, masked=effects, drops=drops.tolist(),
                amplitude=np.linalg.norm(f.reshape(len(x),4,5)[:,:,:2],axis=2).mean(0).tolist(),
                orders=(5*layer.features(q)[...,4]).mean(0).tolist())


def main(mean_control=False):
    rows = json.loads((out/'selection.json').read_text())['runs']
    val, test = [data(sample(400, seed)) for seed in (14014,15015)]
    assert not keys(val) & keys(test)
    for seed in (1001,9010):
        assert not keys(data(sample(400,seed))) & (keys(val) | keys(test))
    noise = np.random.default_rng(16016).uniform(0,.05,(400,49))
    trains = {k:data(sample(400, s))[0] for k,s in zip("ab",(1001,9010))}
    output = []
    for r in rows:
        layer = OrderLayer('free', cut=r['mode']=='free_cut')
        params = list(map(np.asarray, r['scores']['40']['weights']))
        logits, (_, _, blank) = forward(layer, params, np.zeros((1,49)))
        noisy, (_, _, f) = forward(layer, params, noise)
        baseline = blank
        if mean_control:
            baseline = forward(layer, params, trains[r['train']])[1][2].mean(0, keepdims=True)
        a, b = [probe(layer, params, pair, baseline) for pair in (val,test)]
        j = np.argmax(a['drops'],axis=0)
        d = np.array(b['drops'])
        output.append(dict(train=r['train'], mode=r['mode'], seed=r['seed'],
                           blank_amp=np.linalg.norm(blank.reshape(4,5)[:,:2],axis=1).tolist(),
                           blank_logits=logits[0].tolist(), noise_flip=(noisy.argmax(1)!=logits.argmax()).mean(),
                           noise_rms=np.sqrt(np.mean((f-blank)**2)), discovery=a, test=b,
                           chosen=j.tolist(), selected=d[j,np.arange(4)].tolist(),
                           match=(j==d.argmax(0)).tolist()))
    save('activity_mean.json' if mean_control else 'activity.json', output)
    for mode in ('free','free_cut'):
        group = [r for r in output if r['mode']==mode]
        for name in ('blank_amp','noise_flip','noise_rms','match','selected'):
            x = np.array([r[name] for r in group])
            print(mode,name,x.mean(0).round(4),x.std(0,ddof=1).round(4))
        d = np.array([r['test']['drops'] for r in group])
        print('mean amp',np.mean([r['test']['amplitude'] for r in group]),
              'mean drops',d.mean((0,1)), 'distinct',
              [len(set(r['chosen'])) for r in group])


if __name__ == '__main__':
    main()
    main(True)
