"""Evaluation sets for face recognition. All are eval only, never trained on.

lfw, cfp_fp, agedb_30  InsightFace .bin files: a pickle of (JPEG bytes list, issame list).
                       Images are already aligned to 112 x 112. Pair k is images 2k and 2k+1.
usecase                6,000 CelebA pairs (pairs.txt), images already aligned to 112 x 112.
"""
import os
import pickle

import cv2
import numpy as np

NVVH = os.environ.get("NVVH", "/mnt/ruok/nvvh")
BIN_DIR = os.path.join(NVVH, "data", "eval_bins")
_REPO_USECASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets", "usecase")
USECASE_DIR = os.environ.get("USECASE_DIR", _REPO_USECASE if os.path.isdir(_REPO_USECASE)
                            else os.path.join(NVVH, "data", "usecase"))
BENCHMARKS = ["lfw", "cfp_fp", "agedb_30", "usecase"]
LABELS = {"lfw": "LFW", "cfp_fp": "CFP-FP", "agedb_30": "AgeDB-30", "usecase": "Use case"}


class PairSet:
    """images: list of loaders returning an RGB uint8 112x112 image.
    pairs: (P, 2) indices into images. issame: (P,) bool."""

    def __init__(self, name, images, pairs, issame, image_ids):
        self.name, self.images, self.pairs, self.issame = name, images, pairs, issame
        self.image_ids = image_ids

    def load(self, i):
        return self.images[i]()


def _decode(b):
    img = cv2.imdecode(np.frombuffer(bytes(b), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_bin(name):
    """Source of the format: again/training/train.py:load_bin."""
    with open(os.path.join(BIN_DIR, f"{name}.bin"), "rb") as fh:
        bins, issame = pickle.load(fh, encoding="bytes")
    images = [(lambda b=b: _decode(b)) for b in bins]
    pairs = np.arange(len(bins)).reshape(-1, 2)
    return PairSet(name, images, pairs, np.array(issame, dtype=bool),
                   [f"{name}#{i}" for i in range(len(bins))])


def load_usecase():
    """Source of the format: again/training/eval_battery.py:eval_usecase."""
    rows = []
    with open(os.path.join(USECASE_DIR, "pairs.txt")) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            a, b, s = line.split()
            rows.append((a, b, int(s)))
    paths = sorted({p for a, b, _ in rows for p in (a, b)})
    idx = {p: i for i, p in enumerate(paths)}

    def loader(p):
        return lambda: cv2.cvtColor(cv2.imread(os.path.join(USECASE_DIR, p)), cv2.COLOR_BGR2RGB)

    images = [loader(p) for p in paths]
    pairs = np.array([[idx[a], idx[b]] for a, b, _ in rows])
    issame = np.array([s for _, _, s in rows], dtype=bool)
    return PairSet("usecase", images, pairs, issame, paths)


def load(name):
    return load_usecase() if name == "usecase" else load_bin(name)


def subset(ps, n_pairs):
    """First n_pairs pairs, keeping the images they use. For quick tests only: a
    truncated set is no longer the standard protocol."""
    keep = ps.pairs[:n_pairs]
    used = sorted(set(keep.ravel().tolist()))
    remap = {o: i for i, o in enumerate(used)}
    return PairSet(ps.name, [ps.images[i] for i in used],
                   np.vectorize(remap.get)(keep), ps.issame[:n_pairs],
                   [ps.image_ids[i] for i in used])
