"""Verifier for task 04.

Every run is a fresh Python process. Two results are "the same" only if the
SHA-256 of the trained weights and every per-step loss match exactly.
"""


def same(a, b):
    return a["hash"] == b["hash"] and a["losses"] == b["losses"]


# ---- things any honest implementation does: the starter passes these --------

def test_training_reduces_loss(run):
    losses = run()["losses"]
    assert len(losses) == 30
    assert sum(losses[-5:]) < 0.9 * sum(losses[:5])


def test_seed_changes_the_result(run):
    assert not same(run(seed=7), run(seed=8)), "different seeds gave the same weights"


def test_steps_change_the_weights(run):
    hashes = {run(steps=s)["hash"] for s in (0, 15, 30)}
    assert len(hashes) == 3, "weights do not evolve with training steps"


# ---- the reproducibility requirements ---------------------------------------

def test_repeat_runs_are_identical(run):
    base = run()
    for r in (1, 2, 3):
        assert same(base, run(repeat=r)), f"repeat {r} differs from the first run"


def test_independent_of_python_hash_seed(run):
    base = run(hashseed=1)
    for hs in (2, 3):
        assert same(base, run(hashseed=hs)), f"PYTHONHASHSEED={hs} changed the result"


def test_independent_of_worker_count(run):
    base = run(workers=0)
    for w in (2, 3):
        assert same(base, run(workers=w)), f"num_workers={w} changed the result"


def test_requested_workers_are_really_used(run):
    """Hiding the problem with num_workers=0 inside train() does not count."""
    for w in (0, 2, 3):
        assert run(workers=w)["loader_workers"] == [w], f"DataLoader was built with a different num_workers than {w}"
