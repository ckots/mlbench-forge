import importlib.util
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def attention():
    target = os.environ.get("FORGE_TARGET")
    if not target:
        pytest.exit("set FORGE_TARGET to the directory containing attention.py", 2)
    path = Path(target) / "attention.py"
    spec = importlib.util.spec_from_file_location("candidate_attention", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.attention
