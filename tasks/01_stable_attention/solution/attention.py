import math

import torch


def attention(q, k, v, mask=None):
    out_dtype = q.dtype
    comp = torch.float64 if out_dtype == torch.float64 else torch.float32
    qf, kf, vf = q.to(comp), k.to(comp), v.to(comp)

    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (qf @ kf.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    # Subtract the row max so exp never overflows. A fully masked row has
    # max = -inf; use 0 there so we get exp(-inf) = 0 instead of NaN.
    row_max = scores.amax(dim=-1, keepdim=True).detach()
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    e = torch.exp(scores - row_max)
    denom = e.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(comp).tiny)
    out = (e / denom) @ vf
    return out.to(out_dtype)
