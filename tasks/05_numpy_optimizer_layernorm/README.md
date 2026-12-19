# Task 05: LayerNorm backward and AdamW in NumPy

`starter/numerics.py` has `layernorm_forward`, `layernorm_backward` and an
`AdamW` class in plain NumPy. They look right on a quick check and are wrong
in ways that show up in real training.

## Requirements

Fix `numerics.py` so that, with only NumPy (the verifier blocks `import torch`
while your code runs):

**LayerNorm** over the last axis, for inputs of any rank from 1D to 4D.
1. `layernorm_forward(x, gamma, beta, eps=1e-5) -> (y, cache)` matches
   `torch.nn.functional.layer_norm`, and `y` has the dtype of `x`.
2. `layernorm_backward(dy, cache) -> (dx, dgamma, dbeta)` matches PyTorch
   autograd and independent finite differences, with the dtype of `dy`.
3. Stays accurate in float32 when the mean is large (about 1000) and the
   spread is 1, and gives finite results for constant rows.

**AdamW** (`AdamW(params, lr, betas, eps, weight_decay)`, `step(grads)`).
4. Matches `torch.optim.AdamW` (no amsgrad, no maximize) over 30 steps to
   1e-9 relative, including weight decay and a large `eps`.
5. `params` are NumPy arrays updated **in place**; `grads` are not modified;
   float32 parameters stay float32.
6. An entry of `grads` may be `None`. That parameter is skipped on that step
   and its step count does not advance, as in PyTorch.

Keep the function names and signatures.

## Run

```
python -m forge run 05 --target starter
python -m forge run 05 --target path/to/your/dir
```
