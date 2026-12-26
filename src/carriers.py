"""Cycle 8. OPENBLAS_NUM_THREADS=1 python -m src.carriers"""
from time import process_time
import numpy as np
from .model import Layer, sigmoid, init, forward
from .selection import sample, panel, data, keys, fit, save, metrics


CARTESIAN = ('gabor','gabor_center','ring','ring_center')


class Carrier(Layer):
    def __init__(self, mode):
        super().__init__(7, [1,2,3,4], True)
        self.mode = mode
        self.x = self.r*np.cos(self.t)
        self.y = self.r*np.sin(self.t)

    def features(self, q):
        return np.concatenate((super().features(q),sigmoid(q[...,5:])), axis=-1)

    def fields(self, q):
        a,p,m,w,f,u = np.split(q,6,axis=-1)
        amp,mu,s,v,b = map(sigmoid,(a,m,w,f,u))
        width = .05+.95*s
        k = 5*v
        if self.mode in CARTESIAN:
            angle = np.pi*(b-.5)
            along = self.x*np.cos(angle)+self.y*np.sin(angle)
            perp = self.y*np.cos(angle)-self.x*np.sin(angle)
            offset = mu-.5
            z2 = ((along-offset)**2+perp**2)/width**2
            dm = (along-offset)/width**2
            if self.mode.startswith('ring'):
                z2 = ((self.r-mu)/width)**2
                dm = (self.r-mu)/width**2
                offset = 0.0  # radial envelope has no orientation derivative
            carrier = np.pi*along
        else:
            basis = {'radial':self.r, 'phase':1.}[self.mode]
            z2 = ((self.r-mu)/width)**2
            dm = (self.r-mu)/width**2
            carrier = self.t
        arg = k*carrier-p
        if self.mode not in CARTESIAN:
            arg = arg+2*np.pi*(b-.5)*basis
        env = amp*np.exp(-.5*z2)*(1 if self.mode.endswith('_center') else (self.r>0))
        h, sine = env*np.cos(arg), env*np.sin(arg)
        if self.mode in CARTESIAN:
            du = np.pi*perp*(h*offset/width**2-sine*k*np.pi)
        else:
            du = -sine*2*np.pi*basis
        return h, np.stack([h*(1-amp), sine, h*dm*mu*(1-mu),
                            h*z2*.95*s*(1-s)/width, -sine*carrier*k*(1-v),
                            du*b*(1-b)],axis=-2)


def start(mode, seed):
    base = Layer(7,[1,2,3,4],True)
    q,alpha,w,bias = init(base, seed)
    if mode == 'free':
        return base,[q,alpha,w,bias]
    u = np.zeros(4)
    if mode in CARTESIAN:
        t = (np.arange(4)+.5)/4
        u = np.log(t/(1-t))
    weight = np.zeros((4,6,4))
    weight[:,:5] = w.reshape(4,5,4)
    return Carrier(mode),[np.column_stack((q,u)),np.column_stack((alpha,np.full(4,.6))),
                          weight.reshape(24,4),bias]


def run(tag, splits, seeds):
    train, val = data(sample(400,splits[0])), data(sample(100,splits[1]))
    images, safe = panel(splits[2])
    assert not keys(train) & keys(val)
    assert not any(keys(pair) & (keys(train)|keys(val)) for pair in images.values())
    rows = []
    for seed in seeds:
        for mode in ('free','phase','radial','gabor'):
            layer, initial = start(mode,seed)
            params, r = fit(layer,seed,dict(train=train,val=val),initial=initial,shuffle_seed=17001)
            x,y = images['base']
            begin = process_time()
            for _ in range(50):
                forward(layer,params,x)
            r.update(seed=seed,mode=mode,weights=[a.tolist() for a in params],
                     us=(process_time()-begin)*1e6/(50*len(x)))
            for name,(x,y) in images.items():
                pred = forward(layer,params,x)[0].argmax(1)
                r[name] = metrics(y[safe],pred[safe])
                if name=='base':
                    r['full'] = metrics(y,pred)
            rows.append(r)
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),runs=rows))


if __name__ == '__main__':
    run('carriers',(22001,22002,22003),(11,22,33,44,55,66))
    run('carriers_check',(23001,23002,23003),(77,88,99,111,122,133))
