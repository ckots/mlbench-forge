# Task 04: Make training bit-reproducible

`starter/train.py` trains a tiny text classifier. It uses a `DataLoader` with
shuffling, per-sample augmentation noise, dropout, and a thread pool that
computes gradients for four shards of each batch in parallel. It learns fine,
but two runs with the same seed do not produce the same weights.

## Requirements

`train(seed, steps=30, num_workers=0)` must return `(model, losses)` such that
the SHA-256 of the trained weights and every per-step loss are **exactly** equal:

1. Across repeated runs in fresh processes with the same arguments.
2. Across different `PYTHONHASHSEED` values.
3. Across `num_workers` of 0, 2 and 3 (results must not depend on the worker
   count, so setting `num_workers=0` internally does not count).

It must still train: loss falls, different seeds give different weights, and
weights change as `steps` grows. Keep the signature and the return value.

There is more than one cause. Fixing one will make the hashes closer, not equal.
Keeping the thread pool is better engineering than removing it, but the
verifier only checks the results.

## Run

```
python -m forge run 04 --target starter
python -m forge run 04 --target path/to/your/dir
```
