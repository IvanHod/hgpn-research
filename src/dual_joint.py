"""Project score and raw adapted coordinates onto additive window assignments."""
from itertools import permutations
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .dual_run import s,read,probe,dataset,out
from .dual_pairs import ranked
from .dual_report import bootstrap,correct,save

PERM = np.array(list(permutations(range(4))))
# Row at identity of the orthogonal projector onto assignment indicators.
WEIGHT = (1+3*((PERM==np.arange(4)).sum(1)-1))/24


def decompose(layers,p,x):
    _,b,_,_,g,j,*_ = s.first_score(layers,p,x)
    # Each source i tested at all four destinations k.
    op = s.project(b,np.eye(49))[0]
    pg = np.einsum('bipq,kqo->bikpo',op,g,optimize=True)
    n = np.einsum('bikpo,kpo->biko',pg,g)
    nj = np.einsum('bikpo,dkpo->bikod',pg,j)
    e = (g*g).sum(-2)
    ej = np.einsum('kpo,dkpo->kod',g,j)
    idx = np.arange(4)
    values = {}
    for geo,label in [(True,'geo'),(False,'sum')]:
        score,dn,de = s.joint(n[:,PERM,idx],e,geo)
        dn = np.broadcast_to(dn,de.shape)
        grad = 2*(np.einsum('bako,bakod->baod',dn,nj[:,PERM,idx])
                  +np.einsum('bako,kod->baod',de,ej))
        step = 4*s.sigmoid(p[3])*grad
        for key,a in [('score',score),('step',step)]:
            fixed = a[:,0]
            additive = np.einsum('i,bi...->b...',WEIGHT,a)
            residual = fixed-additive
            if not geo:
                assert abs(residual).max()<1e-10
            values[label+'_'+key] = fixed
            if geo:
                values['add_'+key] = additive
                values['res_'+key] = residual
    return values


def run(row,x,y):
    start = process_time()
    layers,_ = s.setup(row['seed'],True,False)
    p = list(map(np.asarray,row['weights']))
    parts = {}
    for chunk in np.split(x.reshape(-1,14,14),40):
        for key,v in decompose(layers,p,chunk).items():
            a = v.reshape(16,2,-1)
            parts.setdefault(key,[]).append(a[:,0]-a[:,1])
    result = {}
    for k,blocks in parts.items():
        v = np.concatenate(blocks)
        result[k] = probe(v[:128],y[0],v[128:]).reshape(4,128)*y[1:]
    return result,process_time()-start


def main():
    rows = read('visible_geo_unit')['runs']
    report,raw = {},{}
    for base in (178091,178101):
        x,y,d,balance = dataset(base)
        x = ranked(x)
        stats = bootstrap(y,d,True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(run,row,x,y) for row in rows]
            runs,cpu = zip(*(job.result() for job in jobs))
        doc = report[str(base)] = dict(balance=balance,cpu=cpu,seeds=[r['seed'] for r in rows])
        hits = {}
        for k in runs[0]:
            v = np.stack([r[k] for r in runs])
            assert np.isfinite(v).all()
            raw[str(base)+'_'+k] = v
            hits[k] = correct(v)
            doc[k] = stats(hits[k])
        for k in ('score','step'):
            for ref in ('add','sum'):
                doc[k+'_minus_'+ref] = stats(hits['geo_'+k]-hits[ref+'_'+k])
        for k,v in doc.items():
            if isinstance(v,dict) and 'ci' in v:
                print(base,k,np.round(100*np.array([v['mean'],*v['ci']]),2))
    save('dual_joint.json',report)
    np.savez_compressed(out/'dual_joint.npz',**raw)


if __name__=='__main__':
    main()
