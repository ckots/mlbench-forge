import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def _target():
    target = os.environ.get("FORGE_TARGET")
    if not target:
        pytest.exit("set FORGE_TARGET to the directory containing packing.py", 2)
    return target


@pytest.fixture(scope="session")
def pack():
    spec = importlib.util.spec_from_file_location("candidate_packing", Path(_target()) / "packing.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pack


@pytest.fixture(scope="session")
def timing():
    """Timing results from one fresh process (see timing_runner.py)."""
    proc = subprocess.run(
        [sys.executable, str(HERE / "timing_runner.py"), _target()],
        capture_output=True, text=True, timeout=600,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT")]
    assert proc.returncode == 0 and lines, f"timing run failed:\n{proc.stderr[-2000:]}"
    return json.loads(lines[-1][len("RESULT"):])
