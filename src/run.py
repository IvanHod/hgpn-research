"""Reproduce the CPU pilot from the repository root."""
import csv
import gzip
import json
import time
from pathlib import Path
import numpy as np
from .shapes import sample, render, gallery
from .model import Layer, init, forward, loss_grad, sigmoid

cfg = json.loads(Path('configs/pilot.json').read_text())
out = Path('results')


def save(name, value):
    (out/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def metrics(y, pred):
    cm = np.bincount(y*4+pred, minlength=16).reshape(4,4)
    recall = cm.diagonal()/cm.sum(1)
    return dict(acc=float((pred==y).mean()), macro=recall.mean(), recall=recall.tolist(),
                precision=(cm.diagonal()/cm.sum(0).clip(1)).tolist(), cm=cm.tolist())


def prepare(size, splits):
    data = {}
    seen = set()
    for key, rows in splits.items():
        x = render(rows, size).reshape(len(rows), -1)
        keys = set(np.rint(x*255).astype('uint8').tobytes() for x in x)
        if seen & keys:
            raise ValueError('duplicate 8-bit image across splits')
        seen |= keys
        data[key] = (x, rows[:,0].astype(int))
    x, y = data['test']
    tx, ty = data['train']
    distances = ((x*x).sum(1)[:,None]+(tx*tx).sum(1)-2*x@tx.T).clip(0)
    near = distances.argmin(1)
    distances[y[:,None]==ty] = np.inf
    idx = np.argsort(distances.min(1))[:8]
    gallery(np.stack([x[idx], tx[distances[idx].argmin(1)]]).reshape(2,8,size,size),
            f'figures/ambiguous{size}.png')
    save(f'audit{size}.json', dict(nearest_train=metrics(y, ty[near]),
         min_cross_class_rmse=np.sqrt(distances.min())/size,
         mean_abs_vs_ss15=abs(x[:100]-render(splits['test'][:100],size,15).reshape(100,-1)).mean(),
         cross_split_duplicates=0))
    for name, col, amount in [('shift',2,1/size), ('rotate',1,np.pi/18)]:
        rows = splits['test'].copy()
        rows[:,col] += amount
        data[name] = (render(rows,size).reshape(len(rows),-1), y)
    return data


def fit(layer, seed, data, *, shuffle_seed=None, snapshots=None, initial=None, epochs=None, objective=loss_grad, predict=forward, lr=None, epoch_cpu=None):
    x, y = data['train']
    vx, vy = data['val']
    rng = np.random.default_rng(seed if shuffle_seed is None else shuffle_seed)
    params = init(layer, seed) if initial is None else [p.copy() for p in initial]
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    best = np.inf
    history = []
    step = 0
    start = time.process_time()
    for epoch in range(1, (cfg["epochs"] if epochs is None else epochs)+1):
        losses, norms = [], []
        for ix in rng.permutation(len(y)).reshape(-1, cfg['batch']):
            step += 1
            ce, grads = objective(layer, params, x[ix], y[ix])
            losses.append(ce)
            norms.append(np.sqrt(sum((g*g).sum() for g in grads)))
            for p, g, a, b in zip(params, grads, m, v):
                a[:] = .9*a+.1*g
                b[:] = .999*b+.001*g*g
                p -= (cfg["lr"] if lr is None else lr)*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)
        if snapshots is not None:
            snapshots.append([p.copy() for p in params])
        logits = predict(layer, params, vx)[0]
        val_ce = (np.logaddexp.reduce(logits, axis=1)-logits[np.arange(len(vy)),vy]).mean()
        history.append([epoch, np.mean(losses), val_ce, (logits.argmax(1)==vy).mean(), max(norms)])
        if epoch_cpu is not None:
            epoch_cpu.append(time.process_time()-start)
        if val_ce < best:
            best, chosen, checkpoint = val_ce, epoch, [p.copy() for p in params]
    if not np.isfinite(history).all():
        raise FloatingPointError
    return checkpoint, dict(epoch=chosen, history=history, train_cpu_s=time.process_time()-start)


def evaluate(layer, params, data, size, name):
    x, y = data['test']
    start = time.process_time()
    for _ in range(100):
        logits, (q, _, f) = forward(layer, params, x)
    result = dict(cpu_us_per_sample=(time.process_time()-start)*1e4/len(x),
                  parameters=sum(p.size for p in params), features=f.shape[1],
                  dot_macs=f.shape[1]*(size**2+4))
    pred = logits.argmax(1)
    result['test'] = metrics(y,pred)
    for key in ['shift','rotate']:
        scores, (_, _, ft) = forward(layer, params, data[key][0])
        transformed = scores.argmax(1)
        result[key] = dict(acc=(transformed==y).mean(), flip=(transformed!=pred).mean(),
                           feature_rms=np.sqrt(np.mean((f-ft)**2)))
    amp = sigmoid(q[...,0])
    result['blank_amp'] = sigmoid(params[0][:,0]).tolist()
    result['class_amp'] = [amp[y==i].mean(0).tolist() for i in range(4)]
    fields = layer.fields(q)[0]
    unit = fields/np.linalg.norm(fields, axis=-1, keepdims=True).clip(1e-12)
    similarity = abs(unit@unit.transpose(0,2,1))
    result['mean_abs_cos'] = similarity[:,*np.triu_indices(4,1)].mean()
    if layer.fractional:
        k = 5*sigmoid(q[...,4])
        result['seam_mean_abs_carrier_jump'] = abs(2*np.sin(k*np.pi)*np.sin(q[...,1])).mean()
    idx = [np.flatnonzero(y==i)[0] for i in range(4)]
    gallery(fields[idx].reshape(4,4,size,size), f'figures/{name}.png', signed=True)
    bad = np.flatnonzero(y!=pred)[:16]
    if len(bad)==16:
        gallery(x[bad].reshape(2,8,size,size), f'figures/errors_{name}.png')
    result['errors'] = [[int(i),int(y[i]),int(pred[i])] for i in bad]
    return result


def main():
    out.mkdir(exist_ok=True)
    Path('figures').mkdir(exist_ok=True)
    splits = {key: sample(count, seed) for (key,count), seed in
              zip(cfg['counts_per_class'].items(), cfg['data_seeds'], strict=True)}
    with gzip.GzipFile(str(out/'samples.csv.gz'), 'wb', mtime=0) as stream:
        stream.write(b'split,label,angle,x,y,radius,width,peak,half_angle\n')
        for key, rows in splits.items():
            for row in rows:
                stream.write((key+','+','.join(map(str,row))+'\n').encode())
    rows = sample(8,42,10)
    gallery(render(rows[rows[:,0].argsort()],7).reshape(10,8,7,7), 'figures/gallery.png', 7)
    summary = []
    for size in cfg['sizes']:
        data = prepare(size, splits)
        for frac in [False, True]:
            layer = Layer(size, cfg['orders'], frac)
            for seed in cfg['model_seeds']:
                name = f"{size}_{'free' if frac else 'fixed'}_{seed}"
                params, result = fit(layer, seed, data)
                result.update(evaluate(layer, params, data, size, name))
                result['weights'] = [p.tolist() for p in params]
                save(name+'.json', result)
                row = [name, result['epoch'], result['test']['acc'], result['shift']['acc'],
                       result['rotate']['acc'], result['train_cpu_s'], result['cpu_us_per_sample']]
                print(*row, flush=True)
                summary.append(row)
    with (out/'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['run','epoch','accuracy','shift','rotation','train_cpu_s','inference_us'])
        writer.writerows(summary)


if __name__ == '__main__':
    main()
