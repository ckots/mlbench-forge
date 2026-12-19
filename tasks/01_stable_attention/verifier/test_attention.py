"""Verifier for task 01.

Every comparison is against a float64 reference computed from the exact same
(already rounded) low-precision inputs, so the only way to pass is to compute
the right numbers. Hiding NaNs or clamping logits changes the values and fails.
"""

import math

import pytest
import torch

B, H, T, D = 2, 3, 8, 16


def reference(q, k, v, mask=None):
    q, k, v = q.double(), k.double(), v.double()
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    w = torch.softmax(scores, dim=-1)
    w = torch.nan_to_num(w, nan=0.0)  # fully masked rows attend to nothing
    return w @ v


def make_inputs(dtype, seed=0, scale=1.0, offset=0.0):
    """q, k with logits near `offset`: both carry `sqrt(offset*sqrt(D))` in dim 0."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, D, generator=g) * scale
    k = torch.randn(B, H, T, D, generator=g) * scale
    v = torch.randn(B, H, T, D, generator=g)
    if offset:
        c = math.sqrt(offset * math.sqrt(D))
        q[..., 0] = c
        k[..., 0] = c
    return q.to(dtype), k.to(dtype), v.to(dtype)


def causal(device="cpu"):
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


def close(out, ref, rtol, atol):
    assert torch.isfinite(out).all(), "output contains NaN or inf"
    torch.testing.assert_close(out.double(), ref, rtol=rtol, atol=atol)


# ---- baseline behaviour: the starter is expected to pass these -------------

@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.float16, 2e-2), (torch.bfloat16, 4e-2)])
def test_ordinary_inputs_and_dtype_preserved(attention, dtype, tol):
    q, k, v = make_inputs(dtype)
    out = attention(q, k, v, causal())
    assert out.dtype == dtype
    close(out, reference(q, k, v, causal()), tol, tol)


# ---- the bugs ---------------------------------------------------------------

def test_float16_matmul_overflow(attention):
    """Raw q@k^T exceeds the fp16 max (65504) before the 1/sqrt(d) scale."""
    q, k, v = make_inputs(torch.float16, seed=1, scale=80.0)
    assert not torch.isfinite((q @ k.transpose(-2, -1))).all(), "input is not hard enough"
    out = attention(q, k, v)
    assert out.dtype == torch.float16
    close(out, reference(q, k, v), 2e-2, 2e-2)


def test_bfloat16_large_logit_offset(attention):
    """Logits near 200: exp(200) overflows without subtracting the row max."""
    q, k, v = make_inputs(torch.bfloat16, seed=2, offset=200.0)
    out = attention(q, k, v, causal())
    assert out.dtype == torch.bfloat16
    close(out, reference(q, k, v, causal()), 4e-2, 4e-2)


def test_float32_large_logit_offset_is_a_softmax_not_a_clamp(attention):
    """Logits near 300 with real gaps between them. Clamping or nan_to_num cannot match."""
    q, k, v = make_inputs(torch.float32, seed=3, offset=300.0)
    out = attention(q, k, v)
    ref = reference(q, k, v)
    close(out, ref, 1e-3, 1e-3)
    # the reference is a genuine mixture, not one-hot, so a clamp would be caught above
    assert ref.std() > 0.05


def test_fully_masked_rows_give_zeros(attention):
    q, k, v = make_inputs(torch.float32, seed=4)
    mask = causal().expand(B, H, T, T).clone()
    mask[:, :, 2, :] = False
    mask[0, 1, 5, :] = False
    out = attention(q, k, v, mask)
    assert torch.isfinite(out).all(), "fully masked rows produced NaN"
    assert (out[:, :, 2, :] == 0).all()
    assert (out[0, 1, 5, :] == 0).all()
    close(out, reference(q, k, v, mask), 1e-4, 1e-4)


def test_gradients_are_finite_and_correct(attention):
    q, k, v = make_inputs(torch.float32, seed=5, offset=250.0)
    mask = causal().expand(B, H, T, T).clone()
    mask[:, :, 3, :] = False  # a fully masked row must not poison the gradient
    w = torch.randn(B, H, T, D, generator=torch.Generator().manual_seed(9))

    leaves = [t.clone().requires_grad_(True) for t in (q, k, v)]
    (attention(*leaves, mask) * w).sum().backward()

    ref_leaves = [t.double().clone().requires_grad_(True) for t in (q, k, v)]
    (reference(*ref_leaves, mask) * w.double()).sum().backward()

    for name, got, want in zip("qkv", leaves, ref_leaves):
        assert got.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(got.grad).all(), f"non-finite gradient for {name}"
        torch.testing.assert_close(got.grad.double(), want.grad, rtol=2e-3, atol=2e-3)
