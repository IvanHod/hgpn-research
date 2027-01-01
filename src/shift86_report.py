"""Six-run summaries and paired comparisons."""
import numpy as np
import matplotlib.pyplot as plt
from .shift85_report import stats, gallery
from .shift85 import read, save, out, DIST
from .shift86 import panel


def report():
    gallery(panel,'shift86')
    models = {}
    for i in (0,1):
        for r in panel(i)[0]:
            models.setdefault('original'+str(r['w']),[]).append(r['original'])
    for r in read('shift86_heads')['rows']:
        key = f"{r['w']}_{r['mode']}_{r['aug']}"
        models.setdefault(key,[]).append(r['scores'])
    for r in read('shift86_probe')['rows']:
        for k,m in r['controls'].items():
            models.setdefault('total_'+k,[]).append(m['scores'])
    doc = {}
    for name,rows in models.items():
        doc[name] = {}
        for k in rows[0]:
            cm = np.sum([a[k]['cm'] for a in rows],0)
            m = {f:stats([a[k][f] for a in rows]) for f in ('acc','ce','flip','macro')}
            m['drop'] = stats([a[k]['lost']-a[k]['gained'] for a in rows])
            m['recall'] = (cm.diagonal()/cm.sum(1)).tolist()
            doc[name][k] = m
    paired = {}
    for name in ['16_uncentered_1','16_mlp_0','16_linear_1','16_wide_1','total_mlp','total_cnn']:
        paired[name] = stats([a['inside0.5']['acc']-b['inside0.5']['acc']
                              for a,b in zip(models['16_mlp_1'],models[name])])
    save('shift86_summary.json',dict(models=doc,inside_half_delta_from_w16=paired))
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name in ['original16','16_mlp_0','16_mlp_1','16_wide_1','total_mlp','total_cnn']:
        for ax,key in zip(axes,('acc','flip')):
            ax.plot(DIST,[doc[name]['inside'+str(d)][key][0] for d in DIST],'.-',label=name)
            ax.set(title=key+' on unclipped pairs',xlabel='Translation (px)',ylim=(0,1))
    axes[0].legend(fontsize=8)
    fig.savefig(out/'shift86_curves.png',dpi=140)


if __name__=='__main__':
    report()
