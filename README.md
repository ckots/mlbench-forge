# mlbench-forge

[![ci](https://github.com/ckots/mlbench-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/ckots/mlbench-forge/actions/workflows/ci.yml)

Six small machine-learning engineering tasks. Each one hands you broken or slow code, a spec, and a test suite that checks the actual numbers. Fix the code, run the tests, see if you got it right.

I built this because most ML portfolios show models that train. The work I wanted to show is the other part of the job: finding out why a loss goes to NaN, why a training step runs out of memory, why two runs with the same seed disagree, and proving the fix is correct instead of saying it looks fine.

It runs on a laptop CPU. No GPU, no downloads, no API keys.

## Try it

```bash
git clone https://github.com/ckots/mlbench-forge.git
cd mlbench-forge
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m forge list             # the six tasks
python -m forge run 01           # run task 01's tests against the broken starter
python -m forge check --all      # sanity check the whole repo (a few minutes)
```

To try a task yourself, copy `tasks/01_stable_attention/starter/` somewhere, fix it, and point the tests at your copy:

```bash
python -m forge run 01 --target path/to/your/copy
```

Each task folder has its own `README.md` with the spec. Read that first, not the solution.

## The tasks

| # | Task | What is wrong with the starter |
|---|------|-------------------------------|
| 01 | [Attention that survives fp16 and bf16](tasks/01_stable_attention) | Softmax overflows, the matmul overflows before scaling, fully masked rows give NaN, and the gradients inherit it |
| 02 | [KV cache for a tiny GPT](tasks/02_kv_cache) | Correct but recomputes the whole context for every token. Add a cache without breaking positions, masking, or the sliding window |
| 03 | [Cut training memory, same gradients](tasks/03_training_memory) | Peak memory is dominated by stored activations and the full logits. Reach 30% of the naive peak without touching the gradients |
| 04 | [Make training bit-reproducible](tasks/04_reproducible_training) | Same seed, different weights, for four unrelated reasons (hash seed, global RNG, worker count, thread race) |
| 05 | [LayerNorm backward and AdamW in NumPy](tasks/05_numpy_optimizer_layernorm) | Looks right, is wrong: a dropped term in the backward pass, L2 decay instead of AdamW, `eps` in the wrong place, one global step counter |
| 06 | [Sequence packing that scales linearly](tasks/06_fast_packing) | Quadratic concatenation and a per-token Python loop. Make it linear, with identical output |

There are 69 tests in total.

## How each task is built

```
tasks/NN_name/
  README.md     the spec you would be given
  meta.yaml     difficulty, skills, the mistakes I expect people to make
  starter/      the broken code
  verifier/     pytest suite, loads whichever code you point it at
  solution/     my reference fix
```

`python -m forge check` is the quality gate for the tasks themselves. For every task it requires that:

1. the starter **fails some tests and passes others**, so the bug is real and the failures are targeted, not a broken import, and
2. the reference solution **passes everything**.

GitHub Actions runs this on every push.

## How I tried to make the tests hard to fool

A test suite that a wrong answer can pass is worse than none. For each task I wrote deliberately wrong "fixes" and checked that the tests rejected them. Examples:

- Wrapping the attention output in `nan_to_num`, or clamping the logits, instead of computing a stable softmax.
- A KV cache that mutates its input, so branching from one prefix corrupts the other branch. Greedy decoding never notices this, so there is a dedicated test.
- Setting `num_workers=0` inside `train()` to dodge the DataLoader problem. The verifier patches `DataLoader` to see what was really requested.
- Importing PyTorch and wrapping `torch.optim.AdamW`. The task 05 verifier disables `import torch` while your code runs.
- A packing function that is fast because it quietly truncates large inputs. The large-input output is compared for exact equality.

All of it is written up in [HARDENING.md](HARDENING.md), including the variants that nearly slipped through.

## How a coding agent did

I ran one fresh coding agent (Claude Sonnet 5.5) on each task, giving it only the spec and the broken starter, then scored its code with the real verifier. It passed all six on the first attempt. None of the mistakes I predicted in each `meta.yaml` showed up, which tells me these tasks are good at demonstrating verifier design and not very hard as a test of current agents. Details, caveats and what would make it a real benchmark are in [SCOREBOARD.md](SCOREBOARD.md).

## Things that went wrong while building this

I would rather you see these than think it all worked first time.

- Task 03's memory baseline included building the reference model, which made the broken starter look 110% of the naive peak. Fixed by measuring forward plus backward only.
- Task 03's reference solution failed its own memory budget on a small batch, because parameters and gradients are a fixed cost. The test shapes had to get bigger.
- Task 06's first speed limit was 8x the reference. A per-token Python loop ran at about 6x and passed. The limit is now 3x, and a correct solution measures about 1.2x.
- Task 04's first verifier took seven minutes on Windows because DataLoader workers were respawned every epoch. Persistent workers and running the independent processes in parallel brought it to about a minute.
- One of my own broken test variants for task 05 had an off-by-one and failed more tests than it should have. I only noticed by checking which tests failed, not just that some did.

## Limits, honestly

- **The solutions are in the repo.** That is fine for a portfolio and for learning, but it means these tasks are spoiled for anyone who looks. Treat it as a demonstration of method, not a hidden benchmark.
- **Three tasks use timing or memory measurements** (03, 04, 06). I made them relative to a reference measured in the same process rather than absolute, and checked the margins, but a very noisy or very slow machine could still flake. If one does, please open an issue with your numbers.
- **CPU only.** That keeps it runnable anywhere, but it means GPU-specific problems (kernel fusion, real fp16 hardware behaviour, multi-GPU) are out of scope.
- **Small models on purpose.** The bugs are real, the scale is not. A bug that shows up at 100M parameters is a different animal to profile.
- **Developed on Windows 11 with Python 3.14 and CPU PyTorch 2.16.** CI uses Linux with Python 3.12. If it breaks on your setup, that is useful to know.
- **Agent results are one run each.** [SCOREBOARD.md](SCOREBOARD.md) has what a coding agent did on every task (it passed all six on the first try, so the tasks are on the easy side for a current agent). That is a single attempt per task, not a benchmark.

## Contributing

A new task, a harder cheat that gets through a verifier, or a flaky test are all welcome as pull requests or issues. A new task needs the same four things: a spec, a starter that fails some tests and passes others, a reference solution, and at least a couple of deliberately wrong variants that the tests reject (add them to `HARDENING.md`).

## License

MIT, see [LICENSE](LICENSE).
