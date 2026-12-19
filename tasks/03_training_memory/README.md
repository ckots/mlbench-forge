# Task 03: Cut training memory without changing the gradients

`starter/train.py` is a small language-model trunk (embedding, 8 residual MLP
blocks, final LayerNorm, vocabulary head) with a naive training step. It is
correct and uses far more memory than it needs: every block keeps all its
activations for backward, and the full `(tokens, vocab)` logits are built at
once. On a real model this is what runs out of memory first.

## Requirements

Rewrite `loss_and_grads(model, x, y)` (and the model, if you need to) so that:

1. It sets `.grad` on every parameter, replacing whatever was there, to the
   gradient of the mean cross-entropy over all `B*T` tokens, and returns that
   loss as a Python `float`.
2. Gradients match a naive reference with relative error below 1e-4 per
   parameter, so no lower precision. The loss matches to 1e-5.
3. Peak CPU memory during the call is at most 30% of the naive step's peak,
   for both `(4, 512)` and `(3, 999)` batches. The second shape is not a
   multiple of any round chunk size.
4. `model(x)` still returns full `(B, T, vocab)` logits, with unchanged
   parameter names and shapes.

Memory is the high-water mark of tensor allocations recorded by the PyTorch
profiler, not process RSS, so it is deterministic.

Hint: there are two separate sources of memory here, and removing only one
does not reach the budget.

## Run

```
python -m forge run 03 --target starter
python -m forge run 03 --target path/to/your/dir
```
