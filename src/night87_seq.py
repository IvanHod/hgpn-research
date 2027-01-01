"""Ordered adaptation within one bank. No residual supervision."""
import numpy as np
from .model import rate, sigmoid, head_grad


def sequential(layer,p,x):
    q,u,w,b = p
    jac = layer.fields(q)[1]
    step = rate(layer,u)
    residual = x
    states,inputs = [],[]
    for i in range(len(q)):
        inputs.append(residual)
        adapted = q[i]+(residual@jac[i].T)*step[i]
        states.append(adapted)
        if i+1<len(q):
            residual = residual-layer.fields(adapted)[0]
    a = np.stack(states,1)
    f = layer.features(a).reshape(len(x),-1)
    return f@w+b,(a,inputs,f)


def objective(layer,p,x,y):
    q,u,w,_ = p
    z,(a,inputs,f) = sequential(layer,p,x)
    loss,dz,da = head_grad(layer,w,z,a,f,y)
    jac = layer.fields(q)[1]
    step = rate(layer,u)
    dr = np.zeros_like(x)
    dj = np.empty_like(jac)
    du = np.empty_like(u)
    for i in reversed(range(len(q))):
        # Carry derivatives of all later residuals through the current field.
        if i+1<len(q):
            da[:,i] -= np.einsum('bp,bdp->bd',dr,layer.fields(a[:,i])[1])
        du[i] = (da[:,i]*(inputs[i]@jac[i].T)).sum(0)*step[i]*(1-sigmoid(u[i]))
        dc = da[:,i]*step[i]
        dj[i] = dc.T@inputs[i]
        dr += dc@jac[i]
    dq = da.sum(0)
    for j in range(6):
        test = q.astype(complex)
        test[:,j] += 1e-20j
        dq[:,j] += (dj*layer.fields(test)[1].imag/1e-20).sum((1,2))
    return loss,[dq,du,f.T@dz,dz.sum(0)]
