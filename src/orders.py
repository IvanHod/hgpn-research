"""Equal-width order controls. OPENBLAS_NUM_THREADS=1 python -m src.orders"""
import time
import numpy as np
from .model import Layer, forward, sigmoid
from .run import cfg, fit, metrics, save, sample
from .mixed import data, keys


class OrderLayer(Layer):
    def __init__(self, mode, cut=False, center=False):
        super().__init__(7, cfg['orders'], mode != 'pilot')
        self.mode = mode
        self.center = center
        if isinstance(center, str):
            self.t[self.r == 0] = {"half_pi": np.pi/2, "pi": np.pi}[center]
        if cut:
            self.t = self.t % (2*np.pi)
            if cut == "negative":
                self.t -= 2*np.pi

    def fields(self, q):
        if self.mode == 'pilot':
            return super().fields(q)
        a, phase, m, w, u = np.split(q, 5, axis=-1)
        amp, mu, sw, f = map(sigmoid, (a, m, w, u))
        width = .05+.95*sw
        z = (self.r-mu)/width
        env = amp*np.exp(-.5*z*z)
        if not self.center:
            env *= self.r > 0
        k = 5*f
        dk = k*(1-f)
        if self.mode == 'soft':
            # Gaussian weights on integer orders, sigma=0.5.
            grid = np.arange(1, 5)[:, None]
            weights = np.exp(-2*(grid-k[..., None])**2)
            weights /= weights.sum(axis=-2, keepdims=True)
            angle = grid*self.t-phase[..., None]
            cosine = weights*np.cos(angle)
            h = env*cosine.sum(axis=-2)
            sine = env*(weights*np.sin(angle)).sum(axis=-2)
            mean = (weights*grid).sum(axis=-2, keepdims=True)
            du = env*4*dk*(cosine*(grid-mean)).sum(axis=-2)
        elif self.mode == 'fixed':
            # Extra sigmoid readout of phase, initialized with zero phase offset.
            angle = self.orders*self.t-phase-(k-self.orders)
            h, sine = env*np.cos(angle), env*np.sin(angle)
            du = sine*dk
        elif self.mode == 'free':
            angle = k*self.t-phase
            h, sine = env*np.cos(angle), env*np.sin(angle)
            du = -sine*self.t*dk
        else:
            raise ValueError(self.mode)
        return h, np.stack([h*(1-amp), sine, h*z/width*mu*(1-mu),
                            h*z*z/width*.95*sw*(1-sw), du], axis=-2)


def run(tag, test_seed, variants, splits=(1001, 2002), seeds=cfg["model_seeds"], *, shuffle_seed=None):
    train, val = data(sample(400, splits[0])), data(sample(100, splits[1]))
    rows = sample(400, test_seed)
    test = data(rows)
    rows[:, 2] += 1/7
    shifted = data(rows)
    assert not keys(train) & keys(val)
    assert not (keys(train) | keys(val)) & (keys(test) | keys(shifted))
    output = {}
    for mode, cut, center in variants:
        layer = OrderLayer(mode, cut, center)
        name = mode + ('_negative' if cut == 'negative' else '') + ('_cut' if cut else '') + ('_center' if center else '')
        if isinstance(center, str):
            name += "_" + center
        runs = output[name] = []
        for seed in seeds:
            params, r = fit(layer, seed, dict(train=train, val=val), shuffle_seed=shuffle_seed)
            r["shuffle_seed"] = seed if shuffle_seed is None else shuffle_seed
            r.update(splits=splits, seed=seed, test_seed=test_seed, weights=[p.tolist() for p in params])
            x, y = test
            start = time.process_time()
            for _ in range(30):
                logits = forward(layer, params, x)[0]
            r['us'] = (time.process_time()-start)*1e6/(30*len(x))
            p = logits.argmax(1)
            q = forward(layer, params, shifted[0])[0].argmax(1)
            r.update(test=metrics(y, p), shift=metrics(y, q), flip=(p!=q).mean())
            runs.append(r)
        acc = np.array([[r[s]['acc'] for s in ('test','shift')] for r in runs])*100
        print(name, acc.round(2).tolist(), acc.mean(0).round(2), acc.std(0, ddof=1).round(2))
    save(tag+'.json', output)


def confirm():
    run("branch", 9009, [("free", cut, False) for cut in (False, True, "negative")],
        splits=(9010, 9011), seeds=(44, 55, 66))


if __name__ == '__main__':
    run('orders', 7007, [(m, False, False) for m in ('pilot','fixed','soft','free')])
    run('origin', 8008, [(m, c, z) for m in ('soft','free')
                         for c, z in [(False, False), (True, False), (False, True)]])
    confirm()
