"""Paired shift experiment, locked to the original 40-epoch budget."""
import numpy as np
from .run import cfg, fit, evaluate, save, sample, render, Layer, out


def main():
    test = sample(400, 4004)
    shifted = test.copy()
    shifted[:,2] += 1/7
    rotated = test.copy()
    rotated[:,1] += np.pi/18
    np.savetxt(out/'fresh.csv', test, delimiter=',')
    for tag, factor in [('control',1), ('wide', .20/.12)]:
        train = sample(400, 1001)
        train[:,2:4] *= factor
        rows = dict(train=train, val=sample(100,2002), test=test, shift=shifted, rotate=rotated)
        data = {k:(render(v,7).reshape(len(v),-1),v[:,0].astype(int)) for k,v in rows.items()}
        sets = {k:{np.rint(a*255).astype('uint8').tobytes() for a in x} for k,(x,_) in data.items()}
        assert not sets['train'] & sets['val']
        assert not (sets['train'] | sets['val']) & (sets['test'] | sets['shift'] | sets['rotate'])
        layer = Layer(7,cfg['orders'])
        for seed in cfg['model_seeds']:
            name = f'{tag}_{seed}'
            params, result = fit(layer, seed, data)
            result.update(evaluate(layer, params, data, 7, name))
            result['weights'] = [p.tolist() for p in params]
            save(name+'.json', result)
            print(name, result['test']['acc'], result['shift']['acc'])


if __name__ == '__main__':
    main()
