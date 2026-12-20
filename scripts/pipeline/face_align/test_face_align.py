#!/usr/bin/env python3
"""Compare the C alignment (face_align.c) with align_face_bgr() in Python.

Build first:  gcc -O2 -std=c99 face_align.c face_align_cli.c -o face_align_cli -lm
Run:          python test_face_align.py [--n 300]

Cases: use-case images with CelebA landmarks, the same landmarks rotated,
scaled and shifted (some crops fall partly outside the frame), and degenerate
landmarks, which both sides must reject.
"""
import argparse
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
# face_pipeline imports detector/recognizer packages that are not in this
# folder; the alignment functions do not need them.
for name in ("detection", "detection.detectors", "recognition", "recognition.models"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["detection.detectors"].make_runner = None
sys.modules["recognition.models"].Embedder = None
from face_pipeline import align_face_bgr  # noqa: E402

DATA = ROOT / "datasets/usecase/detection"


def load_rows(n):
    rows = []
    for line in (DATA / "landmarks.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        rows.append((f[0], np.asarray(f[1:], np.float32).reshape(5, 2)))
    step = max(1, len(rows) // n)
    return rows[::step][:n]


def perturb(lm, rng, w, h):
    ang = np.deg2rad(rng.uniform(-35, 35))
    s = rng.uniform(0.6, 1.8)
    c = lm.mean(axis=0)
    r = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    out = (lm - c) @ r.T * s + c + rng.uniform(-0.25, 0.25, 2) * [w, h]
    return out.astype(np.float32) + rng.normal(0, 1.5, lm.shape).astype(np.float32)


def run_c(exe, img, lm, tmp):
    h, w = img.shape[:2]
    (tmp / "img.bin").write_bytes(np.ascontiguousarray(img).tobytes())
    (tmp / "lm.txt").write_text(" ".join(f"{v:.9g}" for v in lm.reshape(-1)))
    p = subprocess.run([str(exe), str(tmp / "img.bin"), str(w), str(h),
                        str(tmp / "lm.txt"), str(tmp / "out.bin")])
    if p.returncode == 4:
        return None
    if p.returncode:
        raise RuntimeError(f"face_align_cli exit {p.returncode}")
    return np.fromfile(tmp / "out.bin", np.uint8).reshape(112, 112, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--exe", default=str(HERE / "face_align_cli"))
    a = ap.parse_args()
    exe = Path(a.exe)
    if not exe.exists() and exe.with_suffix(".exe").exists():
        exe = exe.with_suffix(".exe")
    rng = np.random.default_rng(0)
    worst, exact, total, outside = 0, 0, 0, 0
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for name, lm in load_rows(a.n):
            img = cv2.imread(str(DATA / "images" / name))
            if img is None:
                continue
            h, w = img.shape[:2]
            for case in (lm, perturb(lm, rng, w, h)):
                ref = align_face_bgr(img, case)
                got = run_c(exe, img, case, tmp)
                d = np.abs(ref.astype(int) - got.astype(int))
                worst = max(worst, int(d.max()))
                exact += int(d.max() == 0)
                total += 1
                outside += int((got == 0).all(axis=2).mean() > 0.02)
        for bad in (np.zeros((5, 2), np.float32), np.full((5, 2), np.nan, np.float32)):
            try:
                align_face_bgr(img, bad)
                py_rejects = False
            except ValueError:
                py_rejects = True
            if not (py_rejects and run_c(exe, img, bad, tmp) is None):
                print("FAIL: degenerate landmarks are not rejected by both")
                return 1
    print(f"cases {total}, bit-exact {exact}, max abs diff {worst}, "
          f"cases with >2% black border {outside}")
    return 0 if worst <= 1 else 1


if __name__ == "__main__":
    sys.exit(main())
