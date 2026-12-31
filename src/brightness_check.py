"""Fresh paired checks at equal mass, including a common amplitude reduction."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .brightness_run import panels, run, read
from .rank_radius import radial
from .brightness_report import bootstrap, correct, save


def main():
    rows = read('visible_geo_unit')['runs']
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for group,base in [('rank',175041),('raw',175051),('ordinary',175061)]:
            modes,y = panels(group,base)
            # Same raw calibration, two pairs of equal-mass conditions.
            modes['blur'] = .7*modes['mass']
            modes['rank_only'] = .7*modes['joint']
            assert max(modes[k].max() for k in ('blur','rank_only'))<=1
            jobs = [pool.submit(run,r,modes,y,base) for r in rows]
            runs,times = zip(*(j.result() for j in jobs))
            radius = np.stack([radial(modes[k]) for k in modes])
            stats = bootstrap(dict(y=y,delta=(radius[...,0]-radius[...,1])*y),group)
            doc = dict(base=base,cpu=times,seeds=[r['seed'] for r in rows],
                       peak=modes['mass'].max())
            for tag,i,j in [('same',2,4),('reduced',1,3)]:
                d = {k:correct(np.stack([r[k] for r in runs])[:,[i,j],0])
                     for k in runs[0]}
                d['random'] = np.mean([d.pop('r'+str(a)) for a in range(5)],0)
                changes = {k:v[:,1]-v[:,0] for k,v in d.items()}
                for k in ('H','P','pixel','random'):
                    changes['G_minus_'+k] = changes['G']-changes[k]
                doc[tag] = {k:stats(v) for k,v in changes.items()}
                doc[tag]['mass_G'] = stats(d['G'][:,0])
                doc[tag]['joint_G'] = stats(d['G'][:,1])
                print(group,tag,[(k,round(doc[tag][k]['mean'],4)) for k in
                      ['pixel','H','P','G','random','G_minus_P']],flush=True)
            report[group] = doc
            save('brightness_check.json',report)


if __name__=='__main__':
    main()
