"""One correlation step in unconstrained coordinates; NumPy, CPU only."""
import numpy as np


def sigmoid(z):
    return .5 + .5*np.tanh(z/2)


class Layer:
    local_error = False

    def __init__(self, size, orders, fractional=False):
        axis = (np.arange(size)+.5)*2/size-1
        y, x = np.meshgrid(axis, axis, indexing='ij')
        self.r = np.hypot(x, y).ravel()/np.sqrt(2)
        self.t = np.arctan2(y, x).ravel()
        self.orders = np.asarray(orders)[:, None]
        self.fractional = fractional

    def fields(self, q):
        # q shape (..., harmonics, coordinates)
        a, phase, m, w = [q[..., i:i+1] for i in range(4)]
        amp, mu, sw = sigmoid(a), sigmoid(m), sigmoid(w)
        width = .05 + .95*sw
        k = self.orders
        if self.fractional:
            f = sigmoid(q[..., 4:5])
            k = 5*f
        z = (self.r-mu)/width
        # The polar angle at the origin is undefined. Use its angular mean
        # for integer orders (zero), mask it for fractional orders as well.
        env = amp*np.exp(-.5*z*z)*(self.r > 0)
        arg = k*self.t-phase
        h = env*np.cos(arg)
        sine = env*np.sin(arg)
        jac = [h*(1-amp), sine, h*z/width*mu*(1-mu),
               h*z*z/width*.95*sw*(1-sw)]
        if self.fractional:
            jac.append(-sine*self.t*5*f*(1-f))
        return h, np.stack(jac, axis=-2)

    def features(self, q):
        a, p, m, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        values = [sigmoid(a)*np.cos(p), sigmoid(a)*np.sin(p),
                  sigmoid(m), .05+.95*sigmoid(w)]
        if self.fractional:
            values.append(sigmoid(q[..., 4]))
        return np.stack(values, axis=-1)


def init(layer, seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(0, .45, (len(layer.orders), 4))
    q[:, 1] = rng.uniform(-np.pi, np.pi, len(q))
    q[:, 3] -= 1
    if layer.fractional:
        q = np.column_stack([q, np.log(layer.orders/(5-layer.orders))])
    return [q, np.full_like(q, .6), rng.normal(0, .2, (q.size, 4)), np.zeros(4)]


def forward(layer, params, x):
    q, alpha, weight, bias = params
    h, j = layer.fields(q)
    corr = (x @ j.reshape(q.size, -1).T).reshape(-1, *q.shape)
    if layer.local_error:
        # Negative gradient of half squared error per field.
        corr -= (j*h[:,None,:]).sum(-1)
    adapted = q + alpha*corr
    features = layer.features(adapted).reshape(len(x), -1)
    return features @ weight + bias, (adapted, corr, features)


def loss_grad(layer, params, x, y):
    q, alpha, weight, _ = params
    logits, (adapted, corr, features) = forward(layer, params, x)
    shifted = logits - logits.max(1, keepdims=True)
    prob = np.exp(shifted)
    norm = prob.sum(1)
    idx = np.arange(len(y)), y
    loss = (np.log(norm)-shifted[idx]).mean()
    prob /= norm[:, None]
    prob[idx] -= 1
    delta = prob/len(y)
    df = (delta @ weight.T).reshape(adapted.shape)
    u, v, m, w = features.reshape(adapted.shape).transpose(2, 0, 1)[:4]
    dq = df.copy()
    dq[..., 0] = (u*df[..., 0]+v*df[..., 1])*(1-sigmoid(adapted[..., 0]))
    dq[..., 1] = u*df[..., 1]-v*df[..., 0]
    dq[..., 2] *= m*(1-m)
    dq[..., 3] *= (w-.05)*(1-w)/.95
    if layer.fractional:
        f = sigmoid(adapted[..., 4:])
        dq[..., 4:] *= f*(1-f)
    # Complex-step Hessian of the spatial field contracted with the batch.
    dj = ((dq*alpha).reshape(len(x), -1).T @ x).reshape(*q.shape, -1)
    base = dq.sum(0)
    for i in range(q.shape[1]):
        z = q.astype(complex)
        z[:, i] += 1e-20j
        h, j = layer.fields(z)
        base[:, i] += (dj*j.imag/1e-20).sum((1, 2))
        if layer.local_error:
            # Differentiate both factors of J(q) h(q) with the same perturbation.
            db = (j*h[:,None,:]).sum(-1).imag/1e-20
            base[:, i] -= (dq.sum(0)*alpha*db).sum(1)
    return loss, [base, (dq*corr).sum(0), features.T @ delta, delta.sum(0)]
