from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

LOSS_CHUNK = 512  # token positions whose logits exist at once


@dataclass
class Config:
    vocab_size: int = 8192
    n_embd: int = 256
    n_layer: int = 8


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln = nn.LayerNorm(cfg.n_embd)
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.pr = nn.Linear(4 * cfg.n_embd, cfg.n_embd)

    def forward(self, x):
        return x + self.pr(F.gelu(self.fc(self.ln(x))))


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.lnf = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

    def hidden(self, idx, recompute=False):
        h = self.emb(idx)
        for block in self.blocks:
            # With recompute, a block keeps only its input; the rest is
            # rebuilt during backward, one block at a time.
            h = checkpoint(block, h, use_reentrant=False) if recompute else block(h)
        return self.lnf(h)

    def forward(self, idx):
        return self.head(self.hidden(idx))


def loss_and_grads(model, x, y):
    for p in model.parameters():
        p.grad = None
    h = model.hidden(x, recompute=True)
    hf = h.reshape(-1, h.shape[-1])
    yf = y.reshape(-1)
    n = yf.numel()

    # The (n, vocab) logits are the largest tensor. Build them one chunk at a
    # time and backpropagate each chunk immediately, accumulating the gradient
    # w.r.t. the hidden states and the head weights.
    hd = hf.detach()
    grad_h = torch.empty_like(hd)
    total = 0.0
    for i in range(0, n, LOSS_CHUNK):
        hc = hd[i:i + LOSS_CHUNK].requires_grad_(True)
        loss_c = F.cross_entropy(model.head(hc), yf[i:i + LOSS_CHUNK], reduction="sum") / n
        loss_c.backward()
        grad_h[i:i + LOSS_CHUNK] = hc.grad
        total += loss_c.item()
    hf.backward(grad_h)
    return total
