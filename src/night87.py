"""5x5 ring+ W2/W4. Single layer, Linear, CE only."""
from dataclasses import dataclass
import sys
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .shift85 import grid, setup, fit, forward, panel, metrics, MOVES
from .shift85_heads import head

@dataclass(frozen=True)
class Study:
    root: Path
    bases: tuple
    first: int

    def write(self,name,data):
        (self.root/name).write_text(json.dumps(data,allow_nan=False,indent=1)+'\n')

    def read(self,name):
        return json.loads((self.root/name).read_text())

    @property
    def starts(self):
        return self.first,self.first+3


DEFAULT = Study(Path('results/night87'),(187011,187051),871)
ROOT,BASES,read,write = DEFAULT.root,DEFAULT.bases,DEFAULT.read,DEFAULT.write


def model(w,seed):
    assert w in (2,4)
    layer,p = setup(w,seed)
    return grid(layer),p


def predictor(mode):
    if mode=='parallel':
        return forward,{}
    from .night87_seq import sequential, objective
    return sequential,dict(predict=sequential,objective=objective)


def run(job):
    mode,seed,aug,ds = job
    x,a,y,v,mask,t = ds
    u = a if aug else x
    rows = []
    if mode=='controls':
        for name,width in [('linear',None),('cnn',2),('cnn',3)]:
            p = []
            r = head(u,y,v,t,mask,name,seed,width,p)
            r.update(mode=name,seed=seed,aug=aug,w=width or 0,weights=[b.tolist() for b in p])
            rows.append(r)
        return rows
    predict,kw = predictor(mode)
    for w in (2,4):
        layer,p = model(w,seed)
        snapshots = []
        _,r = fit(layer,seed,dict(train=(u,y),val=(u,y)),initial=p,epochs=20,
                  lr=.025,shuffle_seed=seed+100,snapshots=snapshots,**kw)
        p = snapshots[-1]
        z = predict(layer,p,v.reshape(-1,25))[0].reshape(len(v),-1,4)
        rows.append(dict(mode=mode,seed=seed,aug=aug,w=w,cpu=r['train_cpu_s'],
                         params=sum(b.size for b in p),mac=174*w,weights=[b.tolist() for b in p],
                         scores=metrics(z,t,mask)))
    return rows


def main(mode,study=DEFAULT):
    with ProcessPoolExecutor(3) as pool:
        datasets = list(pool.map(panel,study.bases))
        for aug in (False,True):
            jobs = [(mode,study.first+3*i+j,aug,ds) for i,ds in enumerate(datasets) for j in range(3)]
            rows = sum(pool.map(run,jobs),[])
            study.write(f'{mode}_{int(aug)}.json',rows)
            for w in sorted(set(r['w'] for r in rows)):
                print(mode,aug,w,np.mean([[r['scores'][k]['acc'] for k in ('all0','inside0.5')]
                                         for r in rows if r['w']==w],0),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
