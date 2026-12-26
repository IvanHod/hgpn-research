"""OPENBLAS_NUM_THREADS=1 python -m src.local_summary [local_check]"""
import json
import sys
import numpy as np
from .local import MODES
from .envelopes import start, forward, sample, data, save
from .run import out


def summary(tag):
    info = json.loads((out/(tag+'.json')).read_text())
    x,y = data(sample(400,info['splits'][2]))
    print('safe',info['safe'],'grad',max(h[-1] for r in info['runs'] for h in r['history']))
    diagnostics = []
    for mode in MODES:
        rows = sorted([r for r in info['runs'] if r['mode']==mode],key=lambda r:r['seed'])
        for budget in ('40','80'):
            group = [r[budget] for r in rows]
            for r,row in zip(rows,group,strict=True):
                assert row['epoch']==1+np.argmin([h[2] for h in r['history'][:int(budget)]])
                for k in ('full','base','right','left','down','up'):
                    cm = np.array(row[k]['cm'])
                    assert cm.sum()==(1600 if k=='full' else info['safe'])
                    assert cm.trace()/cm.sum()==row[k]['acc']
            a = 100*np.array([[row[k]['acc'] for k in ('full','base','right','left','down','up')]
                              for row in group])
            s = np.column_stack((a[:,0],a[:,2:].mean(1)))
            print(mode,budget,s.mean(0).round(2),s.std(0,ddof=1).round(2))
        cm = np.sum([r['full']['cm'] for r in group],0)
        print('errors',cm.sum(1)-cm.diagonal(),'cpu',np.mean([[r['train_cpu_s'],r['us']] for r in rows],0).round(3),
              'directions',a.mean(0)[2:].round(2))
        if mode.endswith('_local'):
            d = s-ref
            print('delta', d.mean(0).round(2),d.std(0,ddof=1).round(2),(d>0).sum(0))
        else:
            ref = s
        for r in rows:
            layer = start(mode,r['seed'])[0]
            p = list(map(np.asarray,r['80']['weights']))
            h,j = layer.fields(p[0])
            logits,(q,_,_) = forward(layer,p,x)
            assert (logits.argmax(1)==y).mean()==r['80']['full']['acc']
            before = ((x[:,None,:]-h)**2).sum(-1)/2
            after = ((x[:,None,:]-layer.fields(q)[0])**2).sum(-1)/2
            layer.local_error = not layer.local_error
            alt,(other,_,_) = forward(layer,p,x)
            delta = p[1]*(j*h[:,None,:]).sum(-1)
            expected = other+(1 if layer.local_error else -1)*delta
            np.testing.assert_allclose(q,expected,atol=1e-11,rtol=0)
            diagnostics.append(dict(mode=mode,seed=r['seed'],before=before.mean(),after=after.mean(),
                                    reduced=(after<before).mean(),negative=(p[1]<0).mean(),
                                    swapped=(alt.argmax(1)==y).mean(),offset_rms=np.sqrt((delta**2).mean())))
        print('before after reduced negative swapped rms',np.mean([list(r.values())[2:] for r in diagnostics
              if r['mode']==mode],0).round(4))
    save(tag+'_probe.json',diagnostics)


if __name__ == '__main__':
    summary(sys.argv[1] if len(sys.argv)>1 else 'local')
