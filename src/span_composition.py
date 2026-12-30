"""Matched rank-eight composition controls. Run python -m src.span_composition."""
import itertools
import numpy as np
from .span_check import shapes,svd_score
from .subspace import setup,restrict,fit_score
from .run import save


def main():
    layers,p = setup(77,True,False)
    # Seven identical distractor directions in each window. Every B has
    # orthonormal columns so all singular values and ridge spectra agree.
    distractors = layers[0].fields(p[0])[0][:7].T
    q = np.linalg.qr(distractors)[0]
    perms = np.array(list(itertools.permutations(range(4))))
    data = {}
    fields = layers[1].fields(p[2])[0]
    for name,img in [*shapes(),*((f'ring{i}',v) for i,v in enumerate(fields))]:
        g = restrict(img.reshape(1,196))
        residual = g-q@(q.T@g)
        residual /= np.linalg.norm(residual,axis=-2,keepdims=True)
        b = np.concatenate([np.broadcast_to(q,(4,49,7)),residual],axis=-1)
        np.testing.assert_allclose(b.transpose(0,2,1)@b-np.eye(8),0,atol=1e-12)
        # Orthogonal mixing removes the distinguished last basis vector.
        rot = np.linalg.qr(np.random.default_rng(62).normal(size=(8,8)))[0]
        values = {}
        for geo in (False,True):
            scores = fit_score(b[perms],g,geo)[0].ravel()
            mixed = fit_score(b[perms]@rot,g,geo)[0].ravel()
            np.testing.assert_allclose(scores,mixed,atol=1e-12,rtol=0)
            assert scores[0]>scores[1:].max()
            values['geo' if geo else 'sum'] = scores.tolist()
        values['svd'] = svd_score(b[perms],g).mean((1,2)).tolist()
        data[name] = values
    save('span_composition.json',dict(permutations=perms.tolist(),cases=data))
    for key in ('sum','geo','svd'):
        v = np.array([row[key] for row in data.values()])
        gap = v[:,0]-v[:,1:].max(1)
        print(key,'stroke, arc',gap[:2],'ring min/median',gap[2:].min(),np.median(gap[2:]))


if __name__=='__main__':
    main()
