import numpy as np


def layernorm_forward(x, gamma, beta, eps=1e-5):
    # Two passes: subtract the mean first, then square. E[x^2] - E[x]^2 loses
    # every digit when the mean is large relative to the spread.
    mean = x.mean(axis=-1, keepdims=True)
    xc = x - mean
    var = (xc * xc).mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = xc * rstd
    y = xhat * gamma + beta
    return y.astype(x.dtype, copy=False), (xhat, rstd, gamma)


def layernorm_backward(dy, cache):
    xhat, rstd, gamma = cache
    lead = tuple(range(dy.ndim - 1))  # every axis except the normalized one
    dgamma = (dy * xhat).sum(axis=lead)
    dbeta = dy.sum(axis=lead)
    # y depends on x directly and through both the mean and the variance.
    dxhat = dy * gamma
    dx = rstd * (
        dxhat
        - dxhat.mean(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    return (
        dx.astype(dy.dtype, copy=False),
        dgamma.astype(dy.dtype, copy=False),
        dbeta.astype(dy.dtype, copy=False),
    )


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = [0] * len(params)  # per parameter, like torch: only steps with a gradient count

    def step(self, grads):
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if g is None:
                continue
            self.t[i] += 1
            t = self.t[i]
            p *= 1.0 - self.lr * self.wd  # decoupled: shrinks p, never touches the gradient
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            bc1 = 1 - self.b1 ** t
            bc2 = 1 - self.b2 ** t
            denom = np.sqrt(self.v[i]) / np.sqrt(bc2) + self.eps  # eps outside the sqrt
            p -= (self.lr / bc1) * self.m[i] / denom
