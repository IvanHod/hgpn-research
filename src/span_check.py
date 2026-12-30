"""Pretraining composition and conditioning probes, CPU."""
import itertools
import numpy as np
from .subspace import restrict,fit_score,project,setup,EPS
from .run import save,out


def svd_score(b,g):
    u,s,_ = np.linalg.svd(b,full_matrices=False)
    vals = (u.swapaxes(-1,-2)@g)**2
    return (vals*(s>1e-10*s[...,:1])[...,None]).sum(-2)/np.maximum((g*g).sum(-2),EPS)


def shapes():
    y,x = np.mgrid[:14,:14]+.5
    for name,d in [('stroke',y-.75*x-2),('arc',np.hypot(x-6,y-8)-5)]:
        yield name,np.exp(-.5*(d/.7)**2)


def diagnostics():
    data = {}
    for name,image in shapes():
        g = restrict(image.reshape(1,196))
        b = g/np.linalg.norm(g,axis=-2,keepdims=True)
        # Same four unit-energy fields and ranks in every permutation.
        perms = np.array(list(itertools.permutations(range(4))))
        scores = [fit_score(b[perms],g,geo)[0].ravel() for geo in [False,True]]
        data[name] = dict(perms=perms.tolist(),arithmetic=scores[0].tolist(),
                          geometric=scores[1].tolist(),svd=svd_score(b[perms],g).mean((1,2)).tolist())
        assert all(np.argmax(s)==0 and s[0]>s[1:].max() for s in scores)
        print(name,[(s[0],np.mean(s[1:]),max(s[1:])) for s in scores])
    rng = np.random.default_rng(62)
    b = rng.normal(size=(4,49,8))
    b /= np.linalg.norm(b,axis=1,keepdims=True)
    g = b[:,:,:1]
    near = b.copy()
    near[:,:,1] = b[:,:,0]+1e-9*b[:,:,1]
    for name,bank in [('full',b),('weak',.01*b),('near',near),('zero',0*b),
                      ('opposite',np.concatenate((g,-g),-1)),('reverse',b[:,:,::-1])]:
        _,_,a = project(bank,g)
        data[name] = dict(rank=np.linalg.matrix_rank(bank).tolist(),
                          condition=np.linalg.cond(a).tolist(),svd=svd_score(bank,g).mean(),
                          raw=fit_score(bank,g,True)[0].item(),
                          normalized=fit_score(bank/np.sqrt(EPS+(bank**2).sum(1,keepdims=True)),g,True)[0].item())
    local = g.copy()
    local[1:] = 0
    data['localized'] = fit_score(b,local,True)[0].item()
    data['blank'] = fit_score(b,0*g,True)[0].item()
    save('span_check.json',data)


def draw():
    import matplotlib.pyplot as plt
    layers,p = setup(77,True,False)
    images = layers[1].fields(p[2][[1,9,21]])[0].reshape(3,14,14)
    fig,axes = plt.subplots(3,5,figsize=(9,5),layout='constrained')
    for i,img in enumerate(images):
        tiles = restrict(img.reshape(1,196)).reshape(4,7,7)
        for j,v in enumerate([img,*tiles]):
            ax = axes[i,j]
            ax.imshow(v,cmap='RdBu_r',vmin=-abs(img).max(),vmax=abs(img).max(),interpolation='nearest')
            ax.axis('off')
            if not j:
                ax.axvline(6.5,color='k',lw=.7)
                ax.axhline(6.5,color='k',lw=.7)
            else:
                ax.set_title(f'{100*(v*v).sum()/(img*img).sum():.1f}%',fontsize=10)
    fig.suptitle('Глобальная ring+ и четыре ограничения · доля энергии')
    fig.savefig(out/'span_tiles.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    diagnostics()
    draw()
