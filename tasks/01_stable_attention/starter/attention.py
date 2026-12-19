import math

import torch


def attention(q, k, v, mask=None):
    """Scaled dot-product attention.

    q, k, v: (batch, heads, seq, dim). mask: bool, broadcastable to
    (batch, heads, q_len, k_len); True means "may attend".
    Returns a tensor with the same dtype as q.
    """
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ k.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    e = torch.exp(scores)
    weights = e / e.sum(dim=-1, keepdim=True)
    return weights @ v
