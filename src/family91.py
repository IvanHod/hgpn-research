"""Cycle 91. One parallel correlation step, with a common physical readout."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from .night87 import Study, model, grid, fit, forward, metrics, panel
from .carriers import Carrier
from .model import sigmoid, Layer

STUDY = Study(Path('results/family91'), (191011,191051), 911)
DIMS = dict(ring=6, polar=5, beta=6, gabor=6, free=7, ellipse=8)


class Family(Carrier):
    bounded = True

    def fields(self,q):
        if self.mode in ('ring_center','gabor_center'):
            return super().fields(q)
        if self.mode in ('polar','radial'):
            self.t = np.arctan2(self.y,self.x)
            if self.mode=='polar':
                return Layer.fields(self,q)
            return super().fields(q)
        a,p,m,w,f,u,n = np.split(q[...,:7],7,axis=-1)
        A,M,S,F,U,N = map(sigmoid,(a,m,w,f,u,n))
        T = sigmoid(q[...,7:8]) if self.mode=='ellipse' else S
        sx,sy = .05+.95*S,.05+.95*T
        theta = np.pi*(U-.5)
        c,s = np.cos(theta),np.sin(theta)
        l = c*self.x+s*self.y
        v = c*self.y-s*self.x
        dx,dy = l-(M-.5),v-(N-.5)
        ex,ey = dx/sx**2,dy/sy**2
        env = A*np.exp(-.5*(dx*ex+dy*ey))
        arg = 5*np.pi*F*l-p
        h,b = env*np.cos(arg),env*np.sin(arg)
        jx = h*dx*ex*.95*S*(1-S)/sx
        jy = h*dy*ey*.95*T*(1-T)/sy
        jac = [h*(1-A),b,h*ex*M*(1-M),jx if self.mode=='ellipse' else jx+jy,
               -b*5*np.pi*l*F*(1-F),
               np.pi*U*(1-U)*(h*(ey*l-ex*v)-b*5*np.pi*F*v),h*ey*N*(1-N)]
        if self.mode=='ellipse':
            jac.append(jy)
        return h,np.stack(jac,-2)


def setup(kind,w,seed):
    _,(q,_,weight,bias) = model(w,seed)
    layer = grid(Family(dict(ring='ring_center',beta='radial',gabor='gabor_center').get(kind,kind)))
    d = DIMS[kind]
    if kind=='beta':
        q[:,5] = 0
    q = np.pad(q,((0,0),(0,2)))[:,:d]
    if d==8:
        q[:,7] = q[:,3]
    extra = np.random.default_rng(seed+5000).normal(0,.2*np.sqrt(8/w),(w,2,4))
    weight = np.concatenate([weight.reshape(w,6,4),extra],1)[:,:d].reshape(-1,4)
    return layer,[q,np.zeros_like(q),weight,bias]


def evaluate(row,x,initial=False):
    layer,p = setup(row['mode'],row['w'],row['seed'])
    if not initial:
        p = list(map(np.asarray,row['weights']))
    z,(q,_,f) = forward(layer,p,x.reshape(-1,25))
    return layer,p,z.reshape(*x.shape[:2],4),q.reshape(*x.shape[:2],row['w'],-1),f.reshape(*x.shape[:2],-1)


def run(job):
    kind,seed,aug,ds = job
    x,a,y,v,mask,t = ds
    u = a if aug else x
    rows = []
    for w in (2,4):
        layer,p = setup(kind,w,seed)
        snapshots = []
        _,r = fit(layer,seed,dict(train=(u,y),val=(u,y)),initial=p,epochs=20,
                  lr=.025,shuffle_seed=seed+100,snapshots=snapshots)
        p = snapshots[-1]
        z = forward(layer,p,v.reshape(-1,25))[0].reshape(len(v),-1,4)
        rows.append(dict(mode=kind,seed=seed,aug=aug,w=w,cpu=r['train_cpu_s'],
                         params=sum(b.size for b in p),mac=29*p[0].size,dim=p[0].size,
                         weights=[b.tolist() for b in p],scores=metrics(z,t,mask)))
    return rows


def train(indices,study=STUDY):
    study.root.mkdir(exist_ok=True)
    for i in indices:
        ds = panel(study.bases[i])
        with ProcessPoolExecutor(3) as pool:
            for aug in (0,1):
                jobs = [(k,study.starts[i]+j,aug,ds) for k in DIMS for j in range(3)]
                rows = sum(pool.map(run,jobs),[])
                study.write(f'runs_{i}_{aug}.json',rows)
                print(i,aug,np.mean([[r['scores'][k]['acc'] for k in ('all0','inside0.5')]
                      for r in rows],axis=0),flush=True)


if __name__=='__main__':
    train(map(int,sys.argv[1:]))
