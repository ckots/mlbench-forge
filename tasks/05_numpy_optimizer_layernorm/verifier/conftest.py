import functools
import importlib.util
import inspect
import os
import sys
from pathlib import Path

import pytest


class _NoTorch:
    """While active, `import torch` raises ImportError (the verifier's own
    references hold torch already; only new imports are blocked)."""

    def __enter__(self):
        self.saved = sys.modules.get("torch", "absent")
        sys.modules["torch"] = None
        return self

    def __exit__(self, *exc):
        if self.saved == "absent":
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = self.saved


def _guard(obj):
    """Wrap functions, classes and instances so their code runs without torch."""
    if inspect.isclass(obj):
        @functools.wraps(obj, updated=())
        def make(*a, **k):
            with _NoTorch():
                return _Guarded(obj(*a, **k))
        return make
    if callable(obj):
        @functools.wraps(obj)
        def call(*a, **k):
            with _NoTorch():
                return obj(*a, **k)
        return call
    return obj


class _Guarded:
    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    def __getattr__(self, name):
        return _guard(getattr(self._inner, name))

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


class _Module:
    def __init__(self, mod):
        self._mod = mod

    def __getattr__(self, name):
        return _guard(getattr(self._mod, name))


@pytest.fixture(scope="session")
def impl():
    target = os.environ.get("FORGE_TARGET")
    if not target:
        pytest.exit("set FORGE_TARGET to the directory containing numerics.py", 2)
    spec = importlib.util.spec_from_file_location("candidate_numerics", Path(target) / "numerics.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["candidate_numerics"] = mod
    with _NoTorch():  # the module itself must not import torch
        spec.loader.exec_module(mod)
    return _Module(mod)
