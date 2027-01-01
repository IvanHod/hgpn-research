"""Fresh panels for the three width-32 banks. No model refitting."""
from concurrent.futures import ProcessPoolExecutor
from time import process_time
import numpy as np
from .local82_probe import calibration,read,save,out,setup,forward
from .local82_train import images,metrics


def verify(row):
    t = process_time()
    doc,errors = calibration(row,100)
    layer,_ = setup(row['width'],row['seed'],row['kind'])
    p = list(map(np.asarray,row['weights']))
    data = images(doc['base'])
    for tag in ('test','shift'):
        x,y = data[tag]
        z = forward(layer,p,x)[0]
        doc[tag] = metrics(y,z.argmax(1))
        doc[tag]['ce'] = (np.logaddexp.reduce(z,1)-z[np.arange(len(y)),y]).mean()
    doc['total_cpu'] = process_time()-t
    return doc,errors


def main():
    raw,summary = {},{}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for stage in ('wide','gabor','residual'):
            rows = [r for r in read('local82_'+stage)['rows'] if r['width']==32]
            docs,values = zip(*pool.map(verify,rows))
            rec = summary[stage] = dict(runs=docs)
            for k in ('test','shift'):
                rec[k] = {m:np.mean([d[k][m] for d in docs]) for m in ('acc','ce','macro')}
            for k in values[0]:
                a = raw[stage+'_'+k] = np.stack([v[k] for v in values])
                ms = np.mean(a*a,axis=2)
                rec[k] = dict(rmse=np.sqrt(ms.mean(0)).tolist(),sd=np.sqrt(ms).std(0).tolist(),
                              by_split=np.sqrt(ms.reshape(2,3,*ms.shape[1:]).mean(1)).tolist())
    np.savez_compressed(out/'local82_fresh.npz',**raw)
    save('local82_fresh.json',summary)


if __name__=='__main__':
    main()
