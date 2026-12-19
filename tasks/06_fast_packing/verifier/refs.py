"""Verifier-owned reference implementations."""

import numpy as np


def slow_ref(docs, block_size, eos_id):
    """Obviously correct, deliberately plain Python."""
    if block_size < 1:
        raise ValueError
    toks, ids = [], []
    for k, d in enumerate(docs):
        for t in d:
            toks.append(int(t))
            ids.append(k)
        toks.append(int(eos_id))
        ids.append(k)
    n = len(toks) // block_size
    t = np.array(toks[: n * block_size], dtype=np.int32).reshape(n, block_size)
    i = np.array(ids[: n * block_size], dtype=np.int32).reshape(n, block_size)
    return t, i


def fast_ref(docs, block_size, eos_id):
    """Linear-time NumPy version, used as the timing yardstick."""
    n = len(docs)
    lens = np.fromiter((len(d) for d in docs), dtype=np.int64, count=n)
    seg = lens + 1
    ends = np.cumsum(seg)
    starts = ends - seg
    total = int(ends[-1]) if n else 0
    stream = np.empty(total, dtype=np.int32)
    for s, l, d in zip(starts.tolist(), lens.tolist(), docs):
        stream[s:s + l] = d
    stream[ends - 1] = eos_id
    ids = np.repeat(np.arange(n, dtype=np.int32), seg)
    nb = total // block_size
    cut = nb * block_size
    return stream[:cut].reshape(nb, block_size), ids[:cut].reshape(nb, block_size)


def make_docs(n, seed, max_len=120, long_every=500):
    """Mostly short documents, some empty, a few much longer than a block."""
    rng = np.random.default_rng(seed)
    lens = rng.integers(0, max_len, size=n)
    lens[::long_every] = rng.integers(1500, 2500, size=len(lens[::long_every]))
    lens[1::97] = 0
    return [rng.integers(0, 50000, size=int(l)).astype(np.int64) for l in lens]
