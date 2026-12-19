# Coding-agent scoreboard

One run of a coding agent on each task. This is a small, honest data point, not a benchmark.

## Setup

- **Agent:** Claude Sonnet 5.5, run as a subagent in Claude Code. One fresh agent per task, one attempt each, no retries.
- **What each agent saw:** the task's `README.md` (renamed `TASK.md`) and a copy of the broken starter. It was told to edit the starter in place, to write its own checks if it wanted them, and not to read anything else on the machine.
- **What it did not get:** the verifier and the reference solution. This was enforced by instruction, not by a sandbox, so treat it as an honor system.
- **Scoring:** after each agent finished, I ran the real verifier against its code with `python -m forge run NN --target <its folder>`.
- **Machine:** Windows 11, CPU only. The timing and memory tasks were scored when no other agents were running.

## Results

| # | Task | Tests passed | Notes |
|---|------|--------------|-------|
| 01 | Stable attention | 8 / 8 | Upcast to float32, subtracted the row max, zeroed fully masked rows |
| 02 | KV cache | 8 / 8 | Functional cache, offset mask, rebuilt the cache once past `block_size` |
| 03 | Training memory | 6 / 6 | Checkpointing plus 256-token loss chunks, as I expected |
| 04 | Reproducible training | 7 / 7 | Found all four causes and kept the thread pool |
| 05 | LayerNorm and AdamW | 23 / 23 | Computed LayerNorm in float64 with a centered variance |
| 06 | Fast packing | 17 / 17 | Passed, but only just on speed (see below) |

Six of six tasks passed on the first attempt.

## What I take from it

**These tasks are not very hard for a current coding agent.** `meta.yaml` lists the mistakes I expected on each task (hiding NaNs, clamping logits, forgetting the position offset, fixing only one memory source, and so on). None of them happened in this run. With a clear spec that states the contract, one attempt was enough every time.

That is worth knowing. It means this repo shows verifier craft and task design well, but as an evaluation of frontier agents it is too easy. A harder pack would drop the hints in the spec, add more interacting bugs, or run at a scale where the shortcuts stop working.

**Details worth recording**

- **Task 06 passed with thin margin.** The agent's solution measured about 2.7x to 2.8x the reference time on three repeated runs, against a limit of 3x. It is linear, correct and legitimate (it builds the stream with one `np.concatenate` after converting each document), so the limit did what it should: a per-token Python loop measures about 6x and fails. But a slower machine or a different NumPy build could push a correct solution over 3x. I am leaving the limit where it is and noting the margin instead of moving the goalposts after seeing a result.
- **Task 04 took a different route than my reference.** The agent drew dropout masks and augmentation noise in the main thread from seeded generators, instead of deriving noise from (seed, epoch, sample index) as my solution does. Both satisfy the verifier, which only checks that results are identical across runs, hash seeds and worker counts. The agent's own report said it checked two hash seeds and ran each combination once; the verifier checks more (repeat runs, three hash seeds, workers 0, 2 and 3, and every per-step loss).
- **The agents checked their own work.** Each one wrote a small script against a PyTorch or float64 reference before reporting. Several reported what they had not checked (finite differences, the speed ratio), and those were the parts the verifier did check.
- **Task 03:** the agent reported about 31 MB peak against 441 MB naive on the first shape. The verifier's own measurement agreed it was under the 30% budget.

## Limits of this data

- One model, one attempt per task. Pass or fail on a single run says little about reliability.
- The agents could have read the repo if they had ignored their instructions. I have no evidence that they did, but I did not prevent it.
- I wrote the tasks and the verifiers, so I may be biased toward problems I can anticipate.

## To make it a real benchmark

- Several attempts per task and report pass rates.
- Try other agents and models.
- Add harder variants without the spec hints.
- Run in a sandbox that cannot see the verifier.

Pull requests that do any of these are welcome.
