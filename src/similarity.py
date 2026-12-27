"""OPENBLAS_NUM_THREADS=1 python -m src.similarity similarity [or similarity_check]"""
import sys
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import compare, hierarchy as h
from .hierarchy_inference import compile_forward
from .run import fit, save, out


def penalty(fields):
    # Four fields per tile. Soft normalization downweights low energy pairs.
    n = np.sqrt((fields**2).sum(-1,keepdims=True)+.1)
    u = fields/n
    g = u @ u.transpose(0,2,1)
    g[:,np.arange(4),np.arange(4)] = 0
    count = len(fields)*12
    du = 4*(g@u)/count
    return (g*g).sum()/count,(du-u*(du*u).sum(-1,keepdims=True))/n


def objective(layers,p,x,y,strength):
    if not strength:
        return h.backward(layers,p,x,y)
    logits,(z,f,c,_,_) = h.forward(layers,p,x)
    ce,delta,d = h.head_grad(layers[0],p[-2],logits,z,f,y)
    fields,jac = layers[0].fields(z.reshape(-1,4,6))
    cost,df = penalty(fields)
    dz = d.reshape(-1,4,6)+strength*np.einsum('bhdk,bhk->bhd',jac,df)
    first,_ = h.vjp(layers[0],p[0],p[1],c,dz)
    return ce+strength*cost,first+[f.T@delta,delta.sum(0)]


def train(seed,strength,ds):
    layers,p = h.setup(1,seed)
    def loss(*args):
        return objective(*args,strength)
    q,r = fit(layers,seed,ds,initial=p,objective=loss,predict=h.forward,
              shuffle_seed=17001,epochs=80,lr=.025)
    return seed,strength,q,r


def diagnostics(layers,p,x):
    z = h.forward(layers,p,x)[1][0].reshape(-1,4,6)
    fields = layers[0].fields(z)[0]
    norm = np.linalg.norm(fields,axis=2,keepdims=True)
    unit = fields/np.maximum(norm,1e-12)
    gram = unit@unit.transpose(0,2,1)
    cos = gram[:,*np.triu_indices(4,1)]
    blank = layers[0].fields(p[0])[0]
    return dict(cost=penalty(fields)[0],cos2=(cos**2).mean(),norm=norm.mean(),
                blank_norm=np.linalg.norm(blank,axis=1).mean(),
                blank_amp=h.sigmoid(p[0][:,0]).mean())


def main(tag):
    if tag=='similarity':
        base,seeds,levels = 54000,(11,22,33),[0,.1,1.]
    elif tag=='similarity_check':
        base,seeds = 55000,(44,55,66)
        levels = [0,json.loads((out/'similarity.json').read_text())['positive']]
    else:
        raise ValueError(tag)
    splits = [base+i for i in (1,2,3)]
    ds,images,safe = compare.dataset(splits)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(train,s,l,ds) for l in levels for s in seeds]
        results = [j.result() for j in jobs]
    val = {l:np.mean([r['history'][r['epoch']-1][2] for _,v,_,r in results if v==l])
           for l in levels}
    positive = min(levels[1:],key=val.get)
    print(tag,safe.sum(),val)
    rows = []
    for seed,l,p,r in results:
        layers = h.setup(1,seed)[0]
        fn = compile_forward(layers,p)
        row = compare.evaluate('h1',seed,p,fn,r,images,safe)
        rows.append(dict(row,strength=l,**diagnostics(layers,p,images['base'][0])))
    for l in levels:
        g = [r for r in rows if r['strength']==l]
        a = 100*np.array([[r['full']['acc'],np.mean([r[k]['acc'] for k in
                        ('left','right','up','down')])] for r in g])
        cm = np.sum([r['full']['cm'] for r in g],0)
        print(l,a.mean(0).round(3),a.std(0,ddof=1).round(2),
              np.mean([[r[k] for k in ('ce','train_cpu_s','us','cost','cos2','norm',
                       'blank_norm','blank_amp')] for r in g],0).round(5),
              cm.sum(1)-cm.diagonal(),cm[1,2]+cm[2,1],
              max(t[4] for r in g for t in r['history']),[r['epoch'] for r in g])
    save(tag+'.json',dict(splits=splits,shuffle=17001,safe=int(safe.sum()),
                          positive=positive,validation=val,runs=rows))


if __name__=='__main__':
    main(sys.argv[1])
