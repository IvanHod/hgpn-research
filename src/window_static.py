"""OPENBLAS_NUM_THREADS=1 python -m src.window_static window_mass [or window_mass_check]."""
import sys
import numpy as np
from . import interactions as m
from .compare import dataset
from .identity_report import read
from .run import metrics,save


def report(tag):
    sources = ('expand_inputs_base','expand_inputs_check') if tag=='window_mass' else ('window_mass_base',)
    doc = read(tag)
    ds,images,_ = dataset(doc['splits'])
    x,y = images['base']
    results = []
    for source in sources:
        old = read(source)
        assert old['splits']==doc['splits']
        for row in old['runs']:
            if row['kind']!='dualchange':
                continue
            w,s = row['width'],row['seed']
            layers = m.setup(s,w,32,'dualchange')[0]
            p = list(map(np.asarray,row['weights']))
            # Average only over training images, separately for each output.
            train_a = m.forward(layers,p,ds['train'][0])[1][-1][-1]
            static = train_a.reshape(-1,4,w,32).sum(2).mean(0)
            np.testing.assert_allclose(static.sum(0),1,atol=1e-12)
            logits,(_,_,_,cache) = m.forward(layers,p,x)
            assert metrics(y,logits.argmax(1))==row['full']
            r,a = cache[2],cache[-1].reshape(len(x),4,w,32)
            mass = a.sum(2,keepdims=True)
            local = np.einsum('btwo,btwod->btod',a/mass,r)
            item = dict(width=w,seed=s,train_mass=static.tolist(),
                        static_tv=float(.5*np.abs(static-.25).sum(0).mean()),
                        dynamic_tv=float(.5*np.abs(mass.squeeze(2)-static).sum(1).mean()))
            for name,weights in [('original',mass.squeeze(2)),('static',static),('equal',.25)]:
                corr = 4*(local*np.asarray(weights)[...,None]).sum(1)
                z = p[2]+1.2*m.sigmoid(p[3])*corr
                alt = layers[1].features(z).reshape(len(x),-1)@p[-2]+p[-1]
                if name=='original':
                    np.testing.assert_allclose(alt,logits,atol=1e-10)
                item[name] = metrics(y,alt.argmax(1))
            results.append(item)
    for w in (8,16):
        g = [r for r in results if r['width']==w]
        assert [r['seed'] for r in g]==[77,88,99]
        print(w,'original static equal',100*np.mean([[r[k]['acc'] for k in ('original','static','equal')] for r in g],0),
              'static/dynamic TV',np.mean([[r['static_tv'],r['dynamic_tv']] for r in g],0))
    save(tag+'_static.json',results)


if __name__=='__main__':
    report(sys.argv[1])
