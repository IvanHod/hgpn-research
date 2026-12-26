"""One correlation step in unconstrained coordinates; NumPy, CPU only."""
import numpy as np


def sigmoid(z):
    return .5 + .5*np.tanh(z/2)


class Layer:
    local_error = False
    steps = 1
    bounded = False
    rate_limit = 1.2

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


def rate(layer, raw):
    return (layer.rate_limit*sigmoid(raw) if layer.bounded else raw)/layer.steps


def direction(layer, q, x):
    h, j = layer.fields(q)
    residual = x[:,None,:]-h if layer.local_error else x[:,None,:]
    return np.einsum('bhdp,bhp->bhd',j,residual)


def forward(layer, params, x):
    q, alpha, weight, bias = params
    h, j = layer.fields(q)
    corr = (x @ j.reshape(q.size, -1).T).reshape(-1, *q.shape)
    if layer.local_error:
        # Negative gradient of half squared error per field.
        corr -= (j*h[:,None,:]).sum(-1)
    alpha = rate(layer, alpha)
    adapted = q + alpha*corr
    if layer.steps == 2:
        adapted = adapted + alpha*direction(layer, adapted, x)
    elif layer.steps != 1:
        raise ValueError(layer.steps)
    features = layer.features(adapted).reshape(len(x), -1)
    return features @ weight + bias, (adapted, corr, features)


def head_grad(layer, weight, logits, adapted, features, y):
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
    return loss, delta, dq


def loss_grad(layer, params, x, y):
    q, alpha, weight, _ = params
    logits, (adapted, corr, features) = forward(layer, params, x)
    loss, delta, dq = head_grad(layer, weight, logits, adapted, features, y)
    raw = alpha
    alpha = rate(layer, raw)
    da = np.zeros_like(alpha)
    if layer.steps == 2:
        mid = q + alpha*corr
        # The direction is a scalar potential gradient, so its Jacobian
        # is symmetric. One complex directional derivative gives the VJP.
        d = direction(layer, mid + 1e-20j*(dq*alpha), x)
        da += (dq*d.real).sum(0)
        dq += d.imag/1e-20
    da += (dq*corr).sum(0)
    da /= layer.steps
    if layer.bounded:
        da *= layer.rate_limit*sigmoid(raw)*(1-sigmoid(raw))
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
    return loss, [base, da, features.T @ delta, delta.sum(0)]
