"""Verifier for task 02.

The expected numbers come from an independent float64 forward pass written
here from the model's state_dict, never from the candidate's own code paths.
"""

import math
import zlib

import pytest
import torch
import torch.nn.functional as F

V, BS, L, NH, C = 64, 32, 2, 4, 32


def build(gpt_mod):
    cfg = gpt_mod.GPTConfig(vocab_size=V, block_size=BS, n_layer=L, n_head=NH, n_embd=C)
    model = gpt_mod.GPT(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
            noise = torch.randn(p.shape, generator=g)
            if "ln" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.1 * noise)
            else:
                p.copy_((0.3 if p.ndim >= 2 else 0.1) * noise)
    return model


def ref_logits(model, idx):
    sd = {k: v.detach().double() for k, v in model.state_dict().items()}
    B, T = idx.shape
    x = sd["tok_emb.weight"][idx] + sd["pos_emb.weight"][:T]
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    for i in range(L):
        p = f"blocks.{i}."
        h = F.layer_norm(x, (C,), sd[p + "ln1.weight"], sd[p + "ln1.bias"])
        q, k, v = (h @ sd[p + "attn.qkv.weight"].T + sd[p + "attn.qkv.bias"]).split(C, -1)
        q, k, v = (t.view(B, T, NH, C // NH).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(C // NH)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        x = x + y @ sd[p + "attn.proj.weight"].T + sd[p + "attn.proj.bias"]
        h = F.layer_norm(x, (C,), sd[p + "ln2.weight"], sd[p + "ln2.bias"])
        h = F.gelu(h @ sd[p + "mlp.fc.weight"].T + sd[p + "mlp.fc.bias"])
        x = x + h @ sd[p + "mlp.proj.weight"].T + sd[p + "mlp.proj.bias"]
    x = F.layer_norm(x, (C,), sd["ln_f.weight"], sd["ln_f.bias"])
    return x @ sd["lm_head.weight"].T


def ref_generate(model, idx, n):
    """Uncached greedy decoding over the last BS tokens, in float64."""
    min_gap = float("inf")
    for _ in range(n):
        lg = ref_logits(model, idx[:, -BS:])[:, -1]
        top2 = lg.topk(2, dim=-1).values
        min_gap = min(min_gap, (top2[:, 0] - top2[:, 1]).min().item())
        idx = torch.cat([idx, lg.argmax(-1, keepdim=True)], dim=1)
    assert min_gap > 1e-3, f"verifier setup: greedy decode has a near tie ({min_gap:.2e})"
    return idx


def prompt(B, P, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (B, P), generator=g)


def close(got, want):
    torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4)


# ---- output correctness: an uncached implementation passes these ------------

@pytest.mark.parametrize("B,P,N,seed", [(1, 5, 12, 0), (3, 8, 16, 1), (2, 1, 20, 2)])
def test_generate_matches_reference(gpt_mod, B, P, N, seed):
    model = build(gpt_mod)
    idx = prompt(B, P, seed)
    out = gpt_mod.generate(model, idx, N)
    assert torch.equal(out, ref_generate(model, idx, N))


def test_generate_past_the_context_window(gpt_mod):
    """Prompt + new tokens exceed block_size: the window must slide correctly."""
    model = build(gpt_mod)
    idx = prompt(2, 20, 3)
    out = gpt_mod.generate(model, idx, 30)
    assert out.shape == (2, 50)
    assert torch.equal(out, ref_generate(model, idx, 30))


# ---- the cache itself --------------------------------------------------------

def test_incremental_logits_match_full_forward(gpt_mod):
    model = build(gpt_mod)
    idx = prompt(2, 12, 4)
    with torch.no_grad():
        logits, past = model(idx[:, :5])
        close(logits, ref_logits(model, idx[:, :5]))
        for t in range(5, 12):
            logits, past = model(idx[:, t:t + 1], past)
            close(logits[:, 0], ref_logits(model, idx[:, :t + 1])[:, -1])


def test_chunked_prefill_uses_correct_positions_and_mask(gpt_mod):
    """Several new tokens at once on top of a past: needs an offset causal mask."""
    model = build(gpt_mod)
    idx = prompt(2, 14, 5)
    with torch.no_grad():
        _, past = model(idx[:, :6])
        logits, _ = model(idx[:, 6:14], past)
    close(logits, ref_logits(model, idx)[:, 6:])


def test_past_is_not_modified_by_use(gpt_mod):
    """Branching: two continuations from one past must not corrupt each other."""
    model = build(gpt_mod)
    idx = prompt(1, 7, 6)
    a, b = torch.tensor([[11]]), torch.tensor([[42]])
    with torch.no_grad():
        _, past = model(idx)
        la, _ = model(a, past)
        lb, _ = model(b, past)
        la_again, _ = model(a, past)
    close(la, ref_logits(model, torch.cat([idx, a], 1))[:, -1:])
    close(lb, ref_logits(model, torch.cat([idx, b], 1))[:, -1:])
    torch.testing.assert_close(la, la_again)


def test_generate_does_linear_work(gpt_mod):
    """Without a cache, generation pushes O(N^2) tokens through the blocks."""
    model = build(gpt_mod)
    B, P, N = 2, 8, 16
    seen = []
    model.blocks[0].register_forward_pre_hook(
        lambda m, args, kwargs: seen.append(
            (args[0] if args else kwargs["x"]).shape[0] * (args[0] if args else kwargs["x"]).shape[1]
        ),
        with_kwargs=True,
    )
    gpt_mod.generate(model, prompt(B, P, 7), N)
    assert sum(seen) <= B * (P + N - 1), f"processed {sum(seen)} token positions, budget {B * (P + N - 1)}"
