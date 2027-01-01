"""Directional Taylor diagnostics for individual local harmonics."""
import numpy as np


def tangent(j):
    u, sigma, _ = np.linalg.svd(j.swapaxes(-1,-2), full_matrices=False)
    keep = sigma > sigma[:, :1]*1e-10
    return u*keep[:, None, :], sigma


def terms(layer, q, delta, eps=1e-4):
    h, j = layer.fields(q)
    # Half of the second directional derivative by differencing Jacobians.
    diff = layer.fields(q+eps*delta)[1]-layer.fields(q-eps*delta)[1]
    linear = np.einsum('btid,idp->btip', delta, j)
    quadratic = np.einsum('btid,btidp->btip', delta, diff)/(4*eps)
    return h, linear, quadratic


def coordinates(field, u):
    return np.einsum('btip,ipd->btid', field, u)
