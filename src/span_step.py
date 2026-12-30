"""Validation only. Diagnose finite steps without selecting or retraining a model."""
import json
import sys
import numpy as np
from . import subspace as s
from .run import out,save
from .compare import dataset


def report(split):
    tag = 'span_'+split
    doc = json.loads((out/(tag+'.json')).read_text())
    assert len(doc['runs'])==12
    x,y = dataset(doc['splits'])[0]['val']
    rows = []
    for row in doc['runs']:
        mode = row['kind']
        geo = mode.startswith('geo')
        layers,_ = s.setup(row['seed'],geo,mode.endswith('raw'))
        p = list(map(np.asarray,row['weights']))
        _,(_,q,_,b,_,_,_,_,start,*_) = s.forward(layers,p,x)
        for ratio in (0,.25,.5,1):
            trial = p[2]+ratio*(q-p[2])
            g = s.restrict(layers[1].fields(trial)[0])
            change = s.fit_score(b,g,geo)[0]-start
            z = layers[1].features(trial).reshape(len(y),-1)@p[-2]+p[-1]
            ce = (np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean()
            if ratio==1:
                np.testing.assert_allclose(ce,row['history'][row['epoch']-1][2])
            rows.append(dict(mode=mode,seed=row['seed'],ratio=ratio,ce=ce,
                             acc=(z.argmax(1)==y).mean(),gain=change.mean(),
                             rise=(change>0).mean(),q05=np.quantile(change,.05)))
    save(tag+'_step.json',rows)


if __name__=='__main__':
    report(sys.argv[1])
