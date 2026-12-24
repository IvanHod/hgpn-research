"""Recompute all test confusion matrices from saved weights and generation metadata."""
import json
import numpy as np
from .run import cfg, out, Layer, render, forward, metrics


def main():
    pilot = np.loadtxt(out/'samples.csv.gz', delimiter=',', skiprows=2001, usecols=range(1,9))
    fresh = np.loadtxt(out/'fresh.csv', delimiter=',')
    for tag in ['7_fixed','7_free','5_fixed','5_free','control','wide']:
        size = 5 if tag.startswith('5') else 7
        rows = pilot if '_' in tag else fresh
        layer = Layer(size, cfg['orders'], 'free' in tag)
        x = render(rows,size).reshape(len(rows),-1)
        runs = []
        for seed in cfg['model_seeds']:
            r = json.loads((out/f'{tag}_{seed}.json').read_text())
            params = list(map(np.array, r['weights']))
            logits = forward(layer, params, x)[0]
            assert metrics(rows[:,0].astype(int), logits.argmax(1)) == r['test']
            assert len(r['history']) == cfg['epochs'] and np.isfinite(r['history']).all()
            assert r['epoch'] == np.argmin(np.array(r['history'])[:,2])+1
            if tag == 'control':
                assert r['weights'] == json.loads((out/f'7_fixed_{seed}.json').read_text())['weights']
            runs.append(r)
        a = np.array([[r[k]['acc'] for k in ('test','shift','rotate')] for r in runs])
        print(tag, a.mean(0).round(5), a.std(0, ddof=1).round(5))
        print('cos, blank, max grad, jump, cpu, us', np.round([
            np.mean([r['mean_abs_cos'] for r in runs]), np.mean([r['blank_amp'] for r in runs]),
            max(h[-1] for r in runs for h in r['history']),
            np.mean([r.get('seam_mean_abs_carrier_jump',0) for r in runs]),
            np.mean([r['train_cpu_s'] for r in runs]),np.mean([r['cpu_us_per_sample'] for r in runs])],4))
        print(np.sum([r['test']['cm'] for r in runs],0))


if __name__ == '__main__':
    main()
