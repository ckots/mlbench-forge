"""LayerNorm (forward and backward) and AdamW in plain NumPy.

Both look right on a quick check and are wrong in ways that matter.
"""

import numpy as np


def layernorm_forward(x, gamma, beta, eps=1e-5):
    """Normalize over the last axis. x: (..., D), gamma and beta: (D,).

    Returns (y, cache). y has the dtype of x.
    """
    mean = x.mean(axis=-1, keepdims=True)
    var = (x * x).mean(axis=-1, keepdims=True) - mean * mean
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = (x - mean) * rstd
    y = xhat * gamma + beta
    return y.astype(x.dtype, copy=False), (xhat, rstd, gamma)


def layernorm_backward(dy, cache):
    """Returns (dx, dgamma, dbeta) for the loss that produced dy."""
    xhat, rstd, gamma = cache
    dgamma = (dy * xhat).sum(axis=0)
    dbeta = dy.sum(axis=0)
    dx = dy * gamma * rstd
    return dx, dgamma, dbeta


class AdamW:
    """AdamW over a list of NumPy arrays, updated in place.

    Matches torch.optim.AdamW (amsgrad=False, maximize=False).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        """grads: list aligned with params; an entry may be None (no gradient)."""
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if g is None:
                continue
            g = g + self.wd * p
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            m_hat = self.m[i] / (1 - self.b1 ** self.t)
            v_hat = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / np.sqrt(v_hat + self.eps)
