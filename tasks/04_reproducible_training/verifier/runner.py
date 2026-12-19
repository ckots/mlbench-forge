"""Runs the candidate's train() in a fresh process and prints a hash of the weights.

usage: runner.py TARGET_DIR SEED STEPS NUM_WORKERS
"""

import hashlib
import json
import sys

target, seed, steps, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, target)  # a real import by name, so spawned workers can unpickle the dataset
import torch.utils.data as tud  # noqa: E402

LOADER_WORKERS = []
_orig_init = tud.DataLoader.__init__


def _recording_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    LOADER_WORKERS.append(self.num_workers)


tud.DataLoader.__init__ = _recording_init  # so a hidden num_workers=0 is visible

import train  # noqa: E402


def weights_hash(model):
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    model, losses = train.train(seed=seed, steps=steps, num_workers=workers)
    print("RESULT" + json.dumps({"hash": weights_hash(model), "losses": losses,
                            "loader_workers": sorted(set(LOADER_WORKERS))}))
