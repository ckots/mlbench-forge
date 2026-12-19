# Task 01: Attention that survives fp16 and bf16

`starter/attention.py` implements scaled dot-product attention. It matches
PyTorch on ordinary float32 inputs and fails in the situations that show up in
real mixed-precision training.

## Requirements

Edit `attention(q, k, v, mask=None)` so that, for float16, bfloat16, float32
and float64 inputs:

1. The output matches a float64 reference computed from the same inputs
   (rtol and atol are set per dtype in the verifier).
2. The output has the same dtype as `q`.
3. A row where the mask allows no key returns zeros, never NaN.
4. Gradients with respect to `q`, `k`, `v` are finite and match the reference,
   including when some rows are fully masked.
5. Inputs whose logits are large (hundreds) still give the correct softmax.

Do not change the function signature. Do not clamp logits or sanitize the
output; the verifier compares values, so those approaches fail.

## Run

```
python -m forge run 01 --target starter     # see the failures
python -m forge run 01 --target path/to/your/dir
```
