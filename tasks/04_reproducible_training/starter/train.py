"""A tiny text classifier trained with a data loader, augmentation noise and a
thread pool that computes gradients for shards of each batch in parallel.

Run twice with the same seed and you do not get the same weights.
"""

import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

WORDS = {
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
}
N_DOCS = 250
DOC_LEN = 12
SHARDS = 4


def build_vocab():
    return {w: i for i, w in enumerate(WORDS)}


class Docs(Dataset):
    def __init__(self):
        self.vocab = build_vocab()
        rng = random.Random(0)
        words = list(WORDS)
        self.docs = [rng.choices(words, k=DOC_LEN) for _ in range(N_DOCS)]
        # label depends on the words themselves, not on their ids
        self.labels = [int(sum(len(w) for w in d) > 5.5 * DOC_LEN) for d in self.docs]

    def __len__(self):
        return N_DOCS

    def __getitem__(self, i):
        counts = torch.zeros(len(self.vocab))
        for w in self.docs[i]:
            counts[self.vocab[w]] += 1
        counts += torch.from_numpy(0.05 * np.random.randn(len(self.vocab))).float()
        return counts, self.labels[i]


class Net(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc2(F.dropout(F.relu(self.fc1(x)), p=0.2, training=self.training))


def shard_grads(model, params, xs, ys, total):
    loss = F.cross_entropy(model(xs), ys, reduction="sum") / total
    return torch.autograd.grad(loss, params), loss.item()


def train(seed, steps=30, num_workers=0):
    """Returns (trained model, list of per-step losses)."""
    torch.manual_seed(seed)
    data = Docs()
    model = Net(len(data.vocab))
    model.train()
    params = list(model.parameters())
    opt = torch.optim.SGD(params, lr=0.1, momentum=0.9)
    loader = DataLoader(
        data, batch_size=32, shuffle=True, num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    losses = []
    pool = ThreadPoolExecutor(SHARDS)
    step = 0
    while step < steps:
        for xb, yb in loader:
            if step >= steps:
                break
            futures = [
                pool.submit(shard_grads, model, params, xs, ys, len(yb))
                for xs, ys in zip(xb.chunk(SHARDS), yb.chunk(SHARDS))
            ]
            total = [torch.zeros_like(p) for p in params]
            step_loss = 0.0
            for f in as_completed(futures):
                grads, l = f.result()
                for t, g in zip(total, grads):
                    t += g
                step_loss += l
            for p, g in zip(params, total):
                p.grad = g
            opt.step()
            losses.append(step_loss)
            step += 1
    pool.shutdown()
    return model, losses
