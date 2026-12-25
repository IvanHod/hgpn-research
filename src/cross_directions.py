"""Fresh directional check on fixed checkpoints with a shared inclusion mask."""
import json
import numpy as np
from .mixed import inside, keys, data
from .orders import OrderLayer
from .run import out, save, metrics, forward, sample


def main():
    base = sample(400, 12012)
    images = {}
    safe = np.ones(len(base), bool)
    for name, delta in zip(('base','right','left','down','up'),
                           [(0,0),(1,0),(-1,0),(0,1),(0,-1)], strict=True):
        rows = base.copy()
        rows[:, 2:4] += np.array(delta)/7
        safe &= np.array([inside(row) for row in rows])
        images[name] = data(rows)
    seen = set().union(*(keys(pair) for pair in images.values()))
    output = {}
    for tag in ('cross_a_common', 'cross_b_common'):
        runs = json.loads((out/(tag+'.json')).read_text())
        train, val = runs['free'][0]['splits']
        assert not seen & (keys(data(sample(400, train))) | keys(data(sample(100, val))))
        results = output[tag] = {}
        for mode, checkpoints in runs.items():
            layer = OrderLayer('free', cut=mode == 'free_cut')
            scores = results[mode] = []
            for r in checkpoints:
                params = list(map(np.asarray, r['weights']))
                scores.append({k: metrics(y[safe], forward(layer, params, x[safe])[0].argmax(1))
                               for k, (x,y) in images.items()})
        for stat in ('acc','macro'):
            a, b = [100*np.array([[row[k][stat] for k in images] for row in results[m]])
                    for m in ('free','free_cut')]
            print(tag, safe.sum(), stat, a.mean(0).round(2), b.mean(0).round(2),
                  (b-a).mean(0).round(2), (b-a).std(0,ddof=1).round(2))
    save('directions.json', dict(test_seed=12012, n=int(safe.sum()), scores=output))


if __name__ == '__main__':
    main()
