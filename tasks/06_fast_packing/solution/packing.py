import numpy as np


def pack(docs, block_size, eos_id):
    if block_size < 1:
        raise ValueError("block_size must be at least 1")
    n = len(docs)
    lens = np.fromiter((len(d) for d in docs), dtype=np.int64, count=n)
    seg = lens + 1  # each document plus its eos
    ends = np.cumsum(seg)
    starts = ends - seg
    total = int(ends[-1]) if n else 0

    # One allocation, each document copied once: linear in the number of tokens.
    stream = np.empty(total, dtype=np.int32)
    for s, l, d in zip(starts.tolist(), lens.tolist(), docs):
        stream[s:s + l] = d
    stream[ends - 1] = eos_id

    ids = np.repeat(np.arange(n, dtype=np.int32), seg)

    n_blocks = total // block_size
    cut = n_blocks * block_size
    return (
        stream[:cut].reshape(n_blocks, block_size).copy(),
        ids[:cut].reshape(n_blocks, block_size).copy(),
    )
