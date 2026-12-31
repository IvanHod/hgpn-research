"""Matched corners and arcs. Each shape also appears translated to a seam."""
import numpy as np
from .shapes import render


def geometry(n, seed):
    rng = np.random.default_rng(seed)
    theta, r, w, peak, a = rng.uniform(
        [-np.pi, .53, .22, .72, .57], [np.pi, .61, .32, 1., 1.03], (12*n, 5)).T
    h = r*(.65+.3*a)
    # Translate only the coordinate closer to the seam. Bound the entire
    # rotated bounding rectangle, including half the stroke and clipping margin.
    vertex = np.stack([np.sin(theta), -np.cos(theta)], 1)*h[:, None]/2
    axis = np.argmin(abs(vertex), axis=1)
    shift = np.eye(2)[axis]*vertex
    # Arc is a minor arc contained in [-r,r] x [-h/2,h/2].
    keep = (abs(vertex).min(1) >= .14) & (np.hypot(r,h/2)+w/2+abs(shift).max(1)<.99)
    idx = np.flatnonzero(keep)[:n]
    if len(idx) < n:
        raise ValueError('insufficient unclipped shapes')
    centers = np.zeros((len(r), 2))
    arc = np.column_stack([2*np.ones(len(r)), theta, centers, r, w, peak, a])
    corner = arc.copy()
    corner[:, 0] = 1
    corner[:, 7] = np.arctan2(r, h)
    pair = np.stack([corner, arc], 1)
    seam = pair.copy()
    seam[:, :, 2:4] -= shift[:, None, :]
    return np.stack([pair[idx], seam[idx]])


def dataset(n, seed):
    rows = geometry(n, seed)
    x = render(rows.reshape(-1, 8), 14).reshape(2, n, 2, 14, 14)
    # Randomize which member is presented first, identically across translations.
    order = np.random.default_rng(seed+1000).permutation(np.arange(n) % 2)
    assert n % 2 == 0
    x = x[:, np.arange(n)[:, None], order[:, None] ^ np.arange(2)]
    return x, 2*order-1  # positive if first is arc


def equal_mass(x):
    return x*(16/x.sum((-1, -2), keepdims=True))


def probe(train, y, test):
    # Paired linear ridge, no intercept. Normalize penalty to the mean
    # diagonal of the training Gram matrix; no test statistics.
    gram = train @ train.T
    penalty = max(np.trace(gram)/len(y), 1e-12)
    alpha = np.linalg.solve(gram+penalty*np.eye(len(y)), y)
    return test @ (train.T @ alpha)


def hit(score, y):
    return np.where(abs(score) < 1e-10, .5, score*y > 0)


def fixed_area(x, seed, k=16):
    """Equal histograms. Sample without replacement proportional to coverage."""
    a = x.reshape(*x.shape[:-2], -1)
    assert (a > 0).sum(-1).min() >= k
    rng = np.random.default_rng(seed)
    ranked = np.log(np.maximum(a, 1e-30))+rng.gumbel(size=a.shape)
    ranked[a == 0] = -np.inf
    indices = np.argpartition(ranked, -k, axis=-1)[..., -k:]
    mask = np.zeros_like(a)
    np.put_along_axis(mask, indices, 1., axis=-1)
    return mask.reshape(x.shape)
