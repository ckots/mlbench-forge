import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

RUNNER = Path(__file__).with_name("runner.py")

# Every process the tests will ask for, as (seed, steps, workers, hashseed, repeat).
# They are independent, so they are started together; starting a Python process
# with torch dominates the cost of this verifier.
PLANNED = [
    (7, 30, 0, 1, 0), (8, 30, 0, 1, 0), (7, 0, 0, 1, 0), (7, 15, 0, 1, 0),
    (7, 30, 0, 1, 1), (7, 30, 0, 1, 2), (7, 30, 0, 1, 3),
    (7, 30, 0, 2, 0), (7, 30, 0, 3, 0),
    (7, 30, 2, 1, 0), (7, 30, 3, 1, 0),
]


@pytest.fixture(scope="session")
def run():
    """run(seed, steps, workers, hashseed, repeat) -> {"hash", "losses"}."""
    target = os.environ.get("FORGE_TARGET")
    if not target:
        pytest.exit("set FORGE_TARGET to the directory containing train.py", 2)

    def execute(key):
        seed, steps, workers, hashseed, _ = key
        env = dict(os.environ, PYTHONHASHSEED=str(hashseed), PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        proc = subprocess.run(
            [sys.executable, str(RUNNER), target, str(seed), str(steps), str(workers)],
            env=env, capture_output=True, text=True, timeout=600,
        )
        lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT")]
        assert proc.returncode == 0 and lines, f"run {key} failed:\n{proc.stderr[-2000:]}"
        return json.loads(lines[-1][len("RESULT"):])

    with ThreadPoolExecutor(4) as pool:
        cache = dict(zip(PLANNED, pool.map(execute, PLANNED)))

    def _run(seed=7, steps=30, workers=0, hashseed=1, repeat=0):
        key = (seed, steps, workers, hashseed, repeat)
        if key not in cache:
            cache[key] = execute(key)
        return cache[key]

    return _run
