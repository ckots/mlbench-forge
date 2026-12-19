import importlib.util
import os
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def gpt_mod():
    target = os.environ.get("FORGE_TARGET")
    if not target:
        pytest.exit("set FORGE_TARGET to the directory containing gpt.py", 2)
    name = "candidate_gpt"
    spec = importlib.util.spec_from_file_location(name, Path(target) / "gpt.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses needs the module registered
    spec.loader.exec_module(mod)
    return mod
