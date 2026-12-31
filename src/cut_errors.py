"""Check paired changes against the pixel seam control on identical samples."""
import numpy as np
from .transfer_run import save
from .cut_run import examples,read
from .edge_probe import EDGES,seam
from .trace_mass import brightness


def outcomes(gap):
    return (gap>1e-12)+.5*(np.abs(gap)<=1e-12)


def main():
    samples = {(i,label,name):x for i,label,name,x in examples() if i>=167001}
    results = {}
    for source in ('init','AC','AD'):
        rows = read('cut_'+source)
        for first in [167001,167003]:
            for label in [0,2]:
                for name in ['natural','matched','fixed']:
                    x = np.concatenate([samples[i,label,name] for i in (first,first+1)])
                    pixel = outcomes(np.stack([seam(x[:,:,EDGES],h) for h in range(4)],1))
                    def get(key):
                        return .5+.5*np.array([np.concatenate([a['data'][key] for a in r['records']
                            if first<=a['panel']<=first+1 and a['label']==label and a['name']==name])
                            for r in rows])
                    old,new = get('after_center_all'),get('after_cut_all')
                    assert new.shape==(3,128,4)
                    d = new-old
                    result = dict(pixel=pixel.mean(),brightness=brightness(x).mean(),
                        fixed=np.maximum(0,d).mean(),lost=np.maximum(0,-d).mean(),
                        changed=(d!=0).mean(),ties=(new==.5).mean(),
                        cut_given_pixel_win=new[:,pixel==1].mean(),
                        both_wrong=((old==0)&(new==0)).mean())
                    if name=='matched':
                        result['swap_changed'] = (get('swap')!=new).mean()
                    results[f'{source}_{first}_{label}_{name}'] = result
                    if first==167003 and name=='matched':
                        print(source,label,result)
    save('cut_errors.json',results)


if __name__=='__main__':
    main()
