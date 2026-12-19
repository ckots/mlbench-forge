"""Verifier for task 05.

Expected values come from PyTorch (autograd and torch.optim.AdamW) and from
central finite differences that need nothing but NumPy. The candidate itself
is loaded and run with `import torch` disabled, so it cannot just wrap PyTorch.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

SHAPES = [(5, 8), (2, 3, 16), (2, 3, 4, 6), (7,)]


def rand(shape, dtype=np.float64, seed=0, scale=1.0):
    return (np.random.default_rng(seed).standard_normal(shape) * scale).astype(dtype)


def torch_ln(x, gamma, beta, eps, dy=None):
    xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    gt = torch.tensor(gamma, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(beta, dtype=torch.float64, requires_grad=True)
    y = F.layer_norm(xt, (x.shape[-1],), gt, bt, eps)
    if dy is None:
        return y.detach().numpy()
    y.backward(torch.tensor(dy))
    return y.detach().numpy(), xt.grad.numpy(), gt.grad.numpy(), bt.grad.numpy()


# ---- LayerNorm ---------------------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("eps", [1e-5, 1e-2])
def test_forward_matches_torch(impl, shape, eps):
    x = rand(shape)
    gamma, beta = rand(shape[-1], seed=1), rand(shape[-1], seed=2)
    y, _ = impl.layernorm_forward(x, gamma, beta, eps)
    np.testing.assert_allclose(y, torch_ln(x, gamma, beta, eps), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dtypes_are_preserved(impl, dtype):
    x = rand((3, 4, 8), dtype)
    gamma, beta = rand(8, dtype, 1), rand(8, dtype, 2)
    y, cache = impl.layernorm_forward(x, gamma, beta)
    dx, dg, db = impl.layernorm_backward(rand((3, 4, 8), dtype, 3), cache)
    assert y.dtype == dx.dtype == dg.dtype == db.dtype == np.dtype(dtype)


@pytest.mark.parametrize("shape", SHAPES)
def test_backward_matches_torch(impl, shape):
    x, dy = rand(shape), rand(shape, seed=3)
    gamma, beta = rand(shape[-1], seed=1), rand(shape[-1], seed=2)
    _, cache = impl.layernorm_forward(x, gamma, beta, 1e-5)
    dx, dg, db = impl.layernorm_backward(dy, cache)
    _, rdx, rdg, rdb = torch_ln(x, gamma, beta, 1e-5, dy)
    np.testing.assert_allclose(dx, rdx, rtol=1e-8, atol=1e-10, err_msg="dx")
    np.testing.assert_allclose(dg, rdg, rtol=1e-8, atol=1e-10, err_msg="dgamma")
    np.testing.assert_allclose(db, rdb, rtol=1e-8, atol=1e-10, err_msg="dbeta")


def test_backward_matches_finite_differences(impl):
    """Independent of PyTorch: loss = sum(w * y), central differences."""
    shape = (3, 5)
    x, w = rand(shape), rand(shape, seed=3)
    gamma, beta = rand(5, seed=1), rand(5, seed=2)

    def loss(x, gamma, beta):
        return float((w * impl.layernorm_forward(x, gamma, beta, 1e-5)[0]).sum())

    _, cache = impl.layernorm_forward(x, gamma, beta, 1e-5)
    got = impl.layernorm_backward(w, cache)
    h = 1e-6
    for k, arg in enumerate((x, gamma, beta)):
        num = np.zeros_like(arg)
        for idx in np.ndindex(arg.shape):
            hi, lo = [a.copy() for a in (x, gamma, beta)], [a.copy() for a in (x, gamma, beta)]
            hi[k][idx] += h
            lo[k][idx] -= h
            num[idx] = (loss(*hi) - loss(*lo)) / (2 * h)
        np.testing.assert_allclose(got[k], num, rtol=1e-5, atol=1e-7, err_msg=("dx", "dgamma", "dbeta")[k])


def test_large_mean_float32_stays_accurate(impl):
    """mean 1000, std 1: E[x^2] - E[x]^2 cancels away every float32 digit."""
    x = (rand((4, 64), np.float32) + np.float32(1000.0)).astype(np.float32)
    gamma, beta = np.ones(64, np.float32), np.zeros(64, np.float32)
    y, _ = impl.layernorm_forward(x, gamma, beta, 1e-5)
    want = torch_ln(x.astype(np.float64), gamma.astype(np.float64), beta.astype(np.float64), 1e-5)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y, want, rtol=0, atol=2e-3)


def test_constant_rows_are_finite(impl):
    x = np.full((3, 8), 4.2)
    gamma, beta = rand(8, seed=1), rand(8, seed=2)
    y, cache = impl.layernorm_forward(x, gamma, beta, 1e-5)
    dx, dg, db = impl.layernorm_backward(rand((3, 8), seed=3), cache)
    np.testing.assert_allclose(y, np.broadcast_to(beta, (3, 8)), atol=1e-6)
    assert all(np.isfinite(a).all() for a in (dx, dg, db))


# ---- AdamW -------------------------------------------------------------------

def run_adamw(impl, steps, hp, grad_fn, dtype=np.float64):
    """Drive candidate and torch with identical gradients; return both parameter lists."""
    shapes = [(4, 3), (5,), (2, 2, 2)]
    init = [rand(s, dtype, 10 + i) for i, s in enumerate(shapes)]
    mine = [a.copy() for a in init]
    ref = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in init]
    opt_mine = impl.AdamW(mine, **hp)
    opt_ref = torch.optim.AdamW(ref, **hp)
    for t in range(steps):
        grads = [grad_fn(t, i, s) for i, s in enumerate(shapes)]
        opt_mine.step([None if g is None else g.astype(dtype) for g in grads])
        for p, g in zip(ref, grads):
            p.grad = None if g is None else torch.tensor(g, dtype=torch.float64)
        opt_ref.step()
    return mine, [p.detach().numpy() for p in ref]


def dense(t, i, s):
    return rand(s, seed=1000 + 31 * t + i)


def check(mine, ref, rtol=1e-9, atol=1e-11):
    for a, b in zip(mine, ref):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


def test_adamw_matches_torch_without_weight_decay(impl):
    hp = dict(lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    check(*run_adamw(impl, 30, hp, dense))


def test_adamw_weight_decay_is_decoupled(impl):
    hp = dict(lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.3)
    check(*run_adamw(impl, 30, hp, dense))


def test_adamw_eps_is_added_outside_the_sqrt(impl):
    hp = dict(lr=1e-2, betas=(0.8, 0.95), eps=1e-2, weight_decay=0.0)
    check(*run_adamw(impl, 30, hp, lambda t, i, s: 0.05 * dense(t, i, s)))


def test_adamw_none_gradients_skip_the_parameter_and_its_step_count(impl):
    """Parameter 1 gets no gradient on most steps; its bias correction must lag."""
    hp = dict(lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)

    def sparse(t, i, s):
        return None if (i == 1 and t % 3 != 0) else dense(t, i, s)

    check(*run_adamw(impl, 30, hp, sparse))


def test_adamw_updates_in_place_and_leaves_gradients_alone(impl):
    p = rand((6,), seed=1)
    g = rand((6,), seed=2)
    before_p, before_g = p.copy(), g.copy()
    opt = impl.AdamW([p], lr=0.1, weight_decay=0.1)
    opt.step([g])
    assert not np.array_equal(p, before_p), "parameter array was not updated in place"
    np.testing.assert_array_equal(g, before_g)


def test_adamw_float32_parameters_stay_float32(impl):
    p = rand((8,), np.float32, 1)
    opt = impl.AdamW([p], lr=0.1)
    opt.step([rand((8,), np.float32, 2)])
    assert p.dtype == np.float32
