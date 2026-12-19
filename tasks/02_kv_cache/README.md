# Task 02: KV cache for a tiny GPT

`starter/gpt.py` is a small GPT (pre-LayerNorm, learned absolute position
embeddings, greedy `generate`). It is correct but recomputes the whole context
for every new token, so decoding N tokens costs O(N^2) work.

## Requirements

Add a key/value cache so that:

1. `model(idx, past=None)` returns `(logits, present)`. `logits` has shape
   `(B, T, vocab)` for the `T` tokens in `idx`. When `past` is given, `idx`
   holds only the new tokens and everything (positions, causal mask) is
   relative to what `past` already covers. `T` may be greater than 1.
2. Results with a cache equal the full uncached forward pass
   (the verifier uses a float64 reference, rtol and atol 1e-4).
3. `present` is a new object. `past` must not be modified, so one past can be
   reused to try several continuations.
4. `generate(model, idx, n)` stays greedy and gives identical tokens, but
   pushes at most `B * (prompt_len + n - 1)` token positions through the
   transformer blocks when everything fits in `block_size`.
5. When prompt plus generated tokens exceed `block_size`, the context is the
   last `block_size` tokens, exactly as in the starter. With learned absolute
   positions this changes every cached key, so the cache cannot just be
   truncated.

Do not rename modules or parameters (`tok_emb`, `pos_emb`, `blocks.N.attn.qkv`
and so on); the verifier's reference reads them from `state_dict()`.

## Run

```
python -m forge run 02 --target starter
python -m forge run 02 --target path/to/your/dir
```
