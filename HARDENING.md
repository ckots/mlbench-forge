# Verifier hardening log

Each entry is an attempted shortcut and how the verifier responds.

## Task 01

| Shortcut | Result |
|----------|--------|
| `torch.nan_to_num` on the output, plain `torch.softmax` | Passes the float32 and fully-masked cases (torch's own softmax is stable), still fails fp16 matmul overflow, bf16 offset and gradient tests. Correctly rejected overall. |
| Clamp logits to [-60, 60] | Fails the float32 offset test (logits near 300 with real gaps), fp16, bf16 and gradients. |

Lesson: the inputs must exercise each bug independently. A fix for only one
failure mode never passes the whole suite.

## Task 02

Each variant starts from the reference solution with one defect added.

| Variant | Caught by |
|---------|-----------|
| Position embeddings not offset for new tokens | Every output and logits test (7 of 8 fail) |
| Cache mutated in place, so a shared past is corrupted by branching | `test_past_is_not_modified_by_use` only. Greedy decoding alone never reveals this, which is why the branching test exists. |
| Correct cache, but `generate` still reruns the whole window each step | `test_generate_does_linear_work` (496 token positions vs a budget of 46) |
| Cache never rebuilt when the context passes `block_size` | `test_generate_past_the_context_window` (learned absolute positions make a truncated cache wrong) |

Lesson: output equality is not enough for a performance task. The verifier
also counts work done, and tests the cache contract directly (chunked
prefill, immutability), because a wrong cache can still produce right tokens
on easy inputs.

## Task 03

Variants start from the reference solution with one change.

| Variant | Peak vs naive | Caught by |
|---------|---------------|-----------|
| Activation checkpointing only (full logits kept) | 51% | `test_peak_memory_within_budget` (budget 30%) |
| Chunked loss only (no recompute) | 66% to 71% | `test_peak_memory_within_budget` |
| bfloat16 on top of both fixes | under budget | `test_loss_and_gradients_match_reference` (1e-4 gradient check) |
| Chunk loss summed, not divided by total tokens | under budget | loss and gradient test |
| Last partial chunk dropped | under budget | gradient test on the 2997-token batch |

Two verifier bugs found while calibrating, both worth keeping in mind:

1. The naive baseline first included building the reference model, which
   inflated it and made the starter look 110% of naive. Both sides are now
   measured as forward plus backward only, with models built beforehand.
2. A relative budget has a floor: parameters and gradients are a fixed cost.
   The reference solution failed a small 999-token batch (38% of a small
   naive peak). Shapes are now large enough that the fixed cost is minor.

## Task 04

Variants start from the reference solution with one cause put back. The
verifier runs each variant in fresh processes.

| Cause put back | Tests that fail |
|----------------|-----------------|
| Vocabulary from `set` order | `test_independent_of_python_hash_seed` only |
| Global numpy RNG for augmentation noise | repeat runs, hash seed, worker count |
| Gradient shards summed in `as_completed` order | repeat runs, hash seed, worker count |
| Dropout on the global RNG shared by threads | repeat runs, hash seed, worker count |
| `num_workers` forced to 0 inside `train()` | `test_requested_workers_are_really_used` only |

Notes:
- The last row exists because the equality checks alone pass when the worker
  count is silently ignored. The runner patches `DataLoader.__init__` to record
  what was actually requested.
- A loss and weights hash must both match. Matching hashes without matching
  losses, or the reverse, would hide a recording bug.
- The first verifier took 7 minutes, mostly Windows spawning DataLoader
  workers every epoch. Persistent workers (with the epoch carried in the sample
  index) and starting the 11 independent runs in parallel brought it to about
  a minute.

## Task 05

Variants start from the reference solution with one change.

| Variant | Tests that fail |
|---------|-----------------|
| Wraps `torch.optim.AdamW` and `F.layer_norm` | Every test errors at load: the verifier disables `import torch` while the candidate loads and runs |
| Weight decay as L2 in the gradient (Adam, not AdamW) | decoupled weight decay, None-gradient test |
| `eps` inside the square root | four AdamW trajectory tests |
| One global step counter instead of per-parameter | only the None-gradient test |
| LayerNorm `dx` treats mean and variance as constants | all backward tests, finite differences |
| `dgamma` and `dbeta` reduced over axis 0 only | backward tests for 3D and 4D shapes, passes 2D |
| Variance as E[x^2] - E[x]^2 | only the large-mean float32 test |

Notes:
- The global-step variant is the sneaky one: it matches PyTorch whenever every
  parameter gets a gradient every step, so it only fails once a gradient is
  `None`. My first attempt at this variant was off by one and failed more
  tests than it should have; checking which tests failed caught it.
- The no-torch guard replaces `sys.modules["torch"]` with `None` only while
  candidate code runs. The verifier's own PyTorch references keep working.

## Task 06

Timing is relative: the candidate is timed against a linear-time NumPy
reference in the same process on the same data, so no threshold depends on
how fast the machine is. Outputs are also compared for exact equality at
both sizes.

| Variant | Result |
|---------|--------|
| Original starter (quadratic concat + per-token loop) | 473x slower than reference, fails the ratio and growth tests |
| Vectorized ids, stream still built by repeated concatenation | 419x slower, fails ratio and growth |
| Fast stream, `doc_ids` built by a list comprehension per token | 6x slower, fails the ratio test only |
| Pads the last partial block instead of dropping it | 8 correctness tests fail |
| Returns `int64` | 13 tests fail |
| Fast, but silently truncates large inputs to 1000 documents | Only the at-scale equality test fails |

What calibration taught me:
- The first limit was 8x. The per-token comprehension variant ran at about
  6x and passed, which a pipeline owner would not accept. A correct solution
  measures about 1.1x to 1.25x across repeated runs, so the limit is now 3x.
- The scaling test is noisier (a correct solution measured 3.5x to 5.3x for
  4x the data), so its limit of 7x leaves room while the starter's ~16x is
  still far outside.
- The truncation variant is why correctness at scale is checked as well as
  on small inputs: a speedup that skips work must not count.
