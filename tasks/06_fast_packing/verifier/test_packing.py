"""Verifier for task 06.

Correctness is checked against plain-Python code. Speed is checked relative to
a linear-time NumPy reference measured in the same process on the same data,
so the thresholds do not depend on how fast the machine is. Outputs on the
large inputs must be exactly equal to the reference too.
"""

import numpy as np
import pytest

from refs import make_docs, slow_ref

MAX_SLOWDOWN = 3.0   # candidate time / reference time on the first size (a correct solution is about 1.2)
MAX_GROWTH = 7.0     # time at 4x the documents / time at 1x (linear is about 4, quadratic 16)


def assert_same(got, want):
    for g, w, name in zip(got, want, ("tokens", "doc_ids")):
        assert g.dtype == np.int32, f"{name} must be int32, got {g.dtype}"
        assert g.shape == w.shape, f"{name} shape {g.shape} != {w.shape}"
        np.testing.assert_array_equal(g, w, err_msg=name)


# ---- correctness: the slow starter passes these ----------------------------

@pytest.mark.parametrize("seed", range(4))
def test_matches_reference_on_random_documents(pack, seed):
    docs = make_docs(300, seed, max_len=40, long_every=50)
    assert_same(pack(docs, 64, 7), slow_ref(docs, 64, 7))


def test_python_lists_and_mixed_integer_dtypes(pack):
    docs = [[1, 2, 3], np.array([4, 5], dtype=np.int16), np.array([6], dtype=np.uint8), [], [7, 8, 9, 10]]
    assert_same(pack(docs, 3, 0), slow_ref(docs, 3, 0))


@pytest.mark.parametrize("docs,block", [
    ([], 4),                                  # nothing at all
    ([[]], 1),                                # one empty document is a single eos
    ([[1, 2, 3]], 8),                         # too short for a block
    ([[1, 2, 3]], 4),                         # exactly one block, eos included
    ([[1, 2], [3, 4], [5, 6]], 3),            # blocks straddle documents
    ([[], [], []], 2),                        # only eos tokens, 3 of them -> one block
    ([list(range(100))], 7),                  # one document spanning many blocks
])
def test_edge_cases(pack, docs, block):
    assert_same(pack(docs, block, 99), slow_ref(docs, block, 99))


@pytest.mark.parametrize("bad", [0, -3])
def test_invalid_block_size_raises_value_error(pack, bad):
    with pytest.raises(ValueError):
        pack([[1, 2, 3]], bad, 0)


# ---- performance ------------------------------------------------------------

def test_outputs_exact_and_inputs_untouched_at_scale(timing):
    for n, r in timing.items():
        assert r["equal"], f"{n} documents: output differs from the reference"
        assert r["intact"], f"{n} documents: the input arrays were modified"


def test_not_much_slower_than_a_linear_numpy_reference(timing):
    r = timing["8000"]
    ratio = r["cand"] / r["ref"]
    assert ratio <= MAX_SLOWDOWN, (
        f"{r['tokens']} tokens: {r['cand'] * 1e3:.0f} ms vs reference {r['ref'] * 1e3:.1f} ms "
        f"({ratio:.0f}x, limit {MAX_SLOWDOWN:.0f}x)"
    )


def test_time_grows_linearly_with_input_size(timing):
    assert "32000" in timing, "too slow to even time at 4x the size"
    growth = timing["32000"]["cand"] / timing["8000"]["cand"]
    assert growth <= MAX_GROWTH, f"4x the documents took {growth:.1f}x the time (linear is about 4)"
