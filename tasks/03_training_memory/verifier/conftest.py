import importlib.util
import os
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def train_mod():
    target = os.environ.get("FORGE_TARGET")
    if not target:
        pytest.exit("set FORGE_TARGET to the directory containing train.py", 2)
    name = "candidate_train"
    spec = importlib.util.spec_from_file_location(name, Path(target) / "train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
