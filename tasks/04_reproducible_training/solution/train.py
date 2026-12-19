import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

WORDS = {
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
}
N_DOCS = 250
DOC_LEN = 12
SHARDS = 4
DROPOUT = 0.2


def build_vocab():
    # Set iteration order depends on PYTHONHASHSEED, so fix an order explicitly.
    return {w: i for i, w in enumerate(sorted(WORDS))}


class Docs(Dataset):
    def __init__(self, seed):
        self.seed = seed
        self.vocab = build_vocab()
        rng = random.Random(0)
        words = sorted(WORDS)
        self.docs = [rng.choices(words, k=DOC_LEN) for _ in range(N_DOCS)]
        self.labels = [int(sum(len(w) for w in d) > 5.5 * DOC_LEN) for d in self.docs]

    def __len__(self):
        return N_DOCS

    def __getitem__(self, j):
        # The sampler encodes the epoch in the index: j = epoch * N_DOCS + i.
        # That keeps workers persistent (no per-epoch respawn) while the noise
        # stays a pure function of (seed, epoch, sample).
        epoch, i = divmod(j, N_DOCS)
        counts = torch.zeros(len(self.vocab))
        for w in self.docs[i]:
            counts[self.vocab[w]] += 1
        # Noise is a pure function of (seed, epoch, sample index), so it does
        # not depend on which worker handles the sample or on worker count.
        rng = np.random.default_rng([self.seed, epoch, i])
        counts += torch.from_numpy(0.05 * rng.standard_normal(len(self.vocab))).float()
        return counts, self.labels[i]


class EpochSampler(Sampler):
    """Shuffles with its own generator, one fresh permutation per epoch."""

    def __init__(self, n, seed):
        self.n, self.seed, self.epoch = n, seed, 0

    def __len__(self):
        return self.n

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 7919 + self.epoch)
        for i in torch.randperm(self.n, generator=g).tolist():
            yield self.epoch * self.n + i


class Net(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x, gen=None):
        h = F.relu(self.fc1(x))
        if self.training and gen is not None:
            # Dropout mask from a generator owned by this shard, never the
            # global RNG that parallel threads would race on.
            keep = torch.rand(h.shape, generator=gen) >= DROPOUT
            h = h * keep / (1.0 - DROPOUT)
        return self.fc2(h)


def shard_grads(model, params, xs, ys, total, shard_seed):
    gen = torch.Generator().manual_seed(shard_seed)
    loss = F.cross_entropy(model(xs, gen), ys, reduction="sum") / total
    return torch.autograd.grad(loss, params), loss.item()


def train(seed, steps=30, num_workers=0):
    torch.manual_seed(seed)
    data = Docs(seed)
    model = Net(len(data.vocab))
    model.train()
    params = list(model.parameters())
    opt = torch.optim.SGD(params, lr=0.1, momentum=0.9)
    # The worker base seed comes from a private generator, so the loader
    # never consumes the global RNG whatever num_workers is.
    sampler = EpochSampler(len(data), seed)
    loader = DataLoader(
        data, batch_size=32, sampler=sampler, num_workers=num_workers,
        persistent_workers=num_workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )
    losses = []
    pool = ThreadPoolExecutor(SHARDS)
    step = 0
    epoch = 0
    while step < steps:
        sampler.epoch = epoch
        for xb, yb in loader:
            if step >= steps:
                break
            futures = [
                pool.submit(shard_grads, model, params, xs, ys, len(yb),
                            seed * 1_000_003 + step * 101 + k)
                for k, (xs, ys) in enumerate(zip(xb.chunk(SHARDS), yb.chunk(SHARDS)))
            ]
            total = [torch.zeros_like(p) for p in params]
            step_loss = 0.0
            for f in futures:  # fixed order, not completion order
                grads, l = f.result()
                for t, g in zip(total, grads):
                    t += g
                step_loss += l
            for p, g in zip(params, total):
                p.grad = g
            opt.step()
            losses.append(step_loss)
            step += 1
        epoch += 1
    pool.shutdown()
    return model, losses
