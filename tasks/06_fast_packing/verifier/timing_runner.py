"""Times the candidate against the verifier's own linear-time reference.

usage: timing_runner.py TARGET_DIR
Prints one line: RESULT {json}. Outputs are compared for exact equality, so a
speedup that skips work is a failure, not a win.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(Path(__file__).parent))
from packing import pack  # noqa: E402
from refs import fast_ref, make_docs  # noqa: E402

BLOCK, EOS = 512, 3
SIZES = (8000, 32000)  # documents; the second is 4x the first
GIVE_UP_RATIO = 50  # if already this much slower than the reference, skip the big size


def best_time(fn, docs, repeats):
    best, out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(docs, BLOCK, EOS)
        best = min(best, time.perf_counter() - t0)
    return best, out


results = {}
for n in SIZES:
    docs = make_docs(n, seed=n)
    before = [d.copy() for d in docs[:50]]
    ref_t, ref_out = best_time(fast_ref, docs, 5)
    cand_t, cand_out = best_time(pack, docs, 1)  # one run first: it may be very slow
    if cand_t < 0.5:
        cand_t = min(cand_t, best_time(pack, docs, 4)[0])
    equal = (
        cand_out[0].dtype == np.int32 and cand_out[1].dtype == np.int32
        and np.array_equal(cand_out[0], ref_out[0]) and np.array_equal(cand_out[1], ref_out[1])
    )
    intact = all(np.array_equal(a, b) for a, b in zip(before, docs[:50]))
    results[str(n)] = {"cand": cand_t, "ref": ref_t, "equal": bool(equal), "intact": bool(intact),
                       "tokens": int(ref_out[0].size)}
    if cand_t > GIVE_UP_RATIO * ref_t:
        break
print("RESULT" + json.dumps(results))
