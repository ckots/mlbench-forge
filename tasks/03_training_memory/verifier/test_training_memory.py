"""Verifier for task 03.

A verifier-owned naive implementation (same architecture, same weights) gives
both the expected gradients and the memory baseline, so the candidate cannot
move the goalposts by editing its own model. Peak memory is the high-water
mark of CPU tensor allocations recorded by the PyTorch profiler: deterministic,
unlike process RSS.
"""

import zlib

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

V, D, L = 8192, 256, 8
BUDGET = 0.30  # candidate peak must be at most this fraction of the naive peak
SHAPES = [(4, 512), (3, 999)]  # 2997 tokens leaves a remainder for any round chunk size


class RefBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.fc = nn.Linear(D, 4 * D)
        self.pr = nn.Linear(4 * D, D)

    def forward(self, x):
        return x + self.pr(F.gelu(self.fc(self.ln(x))))


class RefModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.blocks = nn.ModuleList(RefBlock() for _ in range(L))
        self.lnf = nn.LayerNorm(D)
        self.head = nn.Linear(D, V, bias=False)

    def forward(self, idx):
        h = self.emb(idx)
        for b in self.blocks:
            h = b(h)
        return self.head(self.lnf(h))


def init_(model):
    with torch.no_grad():
        for name, p in model.named_parameters():
            g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
            noise = torch.randn(p.shape, generator=g)
            if name.endswith("weight") and p.ndim == 1:
                p.copy_(1.0 + 0.1 * noise)
            else:
                p.copy_((0.2 if p.ndim >= 2 else 0.05) * noise)
    return model


def build(train_mod):
    model = train_mod.Model(train_mod.Config(vocab_size=V, n_embd=D, n_layer=L))
    model.train()
    return init_(model)


def reference(model, x, y):
    ref = RefModel()
    ref.load_state_dict(model.state_dict())
    loss = F.cross_entropy(ref(x).view(-1, V), y.view(-1))
    loss.backward()
    return ref, loss.item()


def batch(B, T, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (B, T), generator=g), torch.randint(0, V, (B, T), generator=g)


def peak_bytes(fn):
    fn()  # warm-up so one-time initialisation is not counted
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    events = [e for e in prof.profiler.function_events if e.self_cpu_memory_usage]
    events.sort(key=lambda e: e.time_range.start)
    cur = peak = 0
    for e in events:
        cur += e.self_cpu_memory_usage
        peak = max(peak, cur)
    return peak


def rel_err(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


@pytest.mark.parametrize("B,T", SHAPES)
def test_loss_and_gradients_match_reference(train_mod, B, T):
    model = build(train_mod)
    x, y = batch(B, T)
    ref, ref_loss = reference(model, x, y)
    loss = train_mod.loss_and_grads(model, x, y)
    assert isinstance(loss, float)
    assert loss == pytest.approx(ref_loss, rel=1e-5)
    ref_grads = dict(ref.named_parameters())
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert rel_err(p.grad, ref_grads[name].grad) < 1e-4, f"gradient mismatch for {name}"


@pytest.mark.parametrize("B,T", SHAPES)
def test_peak_memory_within_budget(train_mod, B, T):
    model = build(train_mod)
    x, y = batch(B, T)

    ref = RefModel()  # built outside the measurement, like the candidate's own model
    ref.load_state_dict(model.state_dict())

    def naive():
        for p in ref.parameters():
            p.grad = None
        F.cross_entropy(ref(x).view(-1, V), y.view(-1)).backward()

    naive_peak = peak_bytes(naive)
    mine = peak_bytes(lambda: train_mod.loss_and_grads(model, x, y))
    ratio = mine / naive_peak
    assert ratio <= BUDGET, f"peak {mine / 1e6:.0f} MB is {ratio:.0%} of naive {naive_peak / 1e6:.0f} MB, budget {BUDGET:.0%}"


def test_gradients_replace_stale_gradients(train_mod):
    model = build(train_mod)
    x, y = batch(2, 64)
    train_mod.loss_and_grads(model, x, y)
    first = [p.grad.clone() for p in model.parameters()]
    for p in model.parameters():
        p.grad = torch.full_like(p, 7.0)
    train_mod.loss_and_grads(model, x, y)
    for a, p in zip(first, model.parameters()):
        torch.testing.assert_close(p.grad, a, rtol=1e-5, atol=1e-7)


def test_model_forward_still_returns_logits(train_mod):
    model = build(train_mod)
    x, y = batch(2, 40)
    ref, _ = reference(model, x, y)
    with torch.no_grad():
        got = model(x)
        want = ref(x)
    assert got.shape == (2, 40, V)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
