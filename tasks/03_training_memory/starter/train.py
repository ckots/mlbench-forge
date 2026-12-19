from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def forward(self, idx):
        """idx: (B, T) token ids -> logits (B, T, vocab_size)."""
        h = self.emb(idx)
        for block in self.blocks:
            h = block(h)
        return self.head(self.lnf(h))


def loss_and_grads(model, x, y):
    """One training step's forward and backward.

    Sets `.grad` on every parameter (replacing any existing gradient) to the
    gradient of the mean cross-entropy over all B*T tokens, and returns that
    loss as a Python float.
    """
    for p in model.parameters():
        p.grad = None
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1))
    loss.backward()
    return loss.item()
