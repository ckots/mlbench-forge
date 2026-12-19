# Task 06: Sequence packing that scales linearly

`starter/packing.py` packs variable-length documents into fixed-size training
blocks, the way language-model pretraining pipelines do. It is correct and
far too slow: it rebuilds the whole token array for every document
(quadratic) and fills `doc_ids` one token at a time in Python.

## Requirements

Make `pack(docs, block_size, eos_id) -> (tokens, doc_ids)` fast without
changing what it returns (the contract is in the docstring):

1. Output is exactly equal to the reference for every input, including empty
   documents, documents longer than a block, no documents, and input too short
   for one block. Both arrays are `int32` with shape `(n_blocks, block_size)`.
2. `block_size < 1` raises `ValueError`. Inputs are never modified.
3. On 8,000 documents (about 480,000 tokens) it takes at most 3 times as long
   as a linear-time NumPy reference measured in the same process. The ratio,
   not the absolute time, is what is checked.
4. Quadrupling the number of documents takes at most 7 times as long
   (linear is about 4, the starter's behaviour is about 16).

Timing runs in a fresh process, takes the best of several runs, and compares
the outputs for exact equality at both sizes, so skipping work does not help.

## Run

```
python -m forge run 06 --target starter
python -m forge run 06 --target path/to/your/dir
```
