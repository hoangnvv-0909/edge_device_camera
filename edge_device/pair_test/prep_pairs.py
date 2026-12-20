"""Chuan bi cap anh da can cho pair_test. Chon N cap can bang (same/diff) tu datasets/usecase/pairs.txt,
chia cac anh duy nhat thanh lo <= 100 anh (SPIFFS), ghi data/pNNN.bin (RGB888 112x112) + mf_model.espdl.
Dung:  py prep_pairs.py --plan [--pairs 250] [--seed 11]
       py prep_pairs.py --batch K
"""
import argparse, json, shutil
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
USECASE = ROOT / "datasets/usecase"
MODEL = ROOT / "models/int8/mobilefacenet_webface4m_int8.espdl"
MANIFEST = HERE / "pair_manifest.json"
BATCH = 120  # 120 anh x 37 KB + model 1.1 MB = 5.6 MB; SPIFFS 8 MB chi dung duoc ~6.2 MB (140 anh bi day)


def plan(n_pairs, seed):
    rows = [l.split() for l in (USECASE / "pairs.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    same = [r for r in rows if r[2] == "1"]
    diff = [r for r in rows if r[2] == "0"]
    rng = np.random.RandomState(seed)
    half = n_pairs // 2
    pick = [same[i] for i in rng.permutation(len(same))[:half]] + [diff[i] for i in rng.permutation(len(diff))[:half]]
    pick = [pick[i] for i in rng.permutation(len(pick))]  # tron de moi fold deu can bang gan dung
    images = sorted({p for a, b, _ in pick for p in (a, b)})
    batches = [images[i:i + BATCH] for i in range(0, len(images), BATCH)]
    MANIFEST.write_text(json.dumps({"seed": seed, "pairs": pick, "batches": batches}, indent=1))
    print(len(pick), "cap,", len(images), "anh duy nhat,", len(batches), "lo")


def write_batch(k):
    man = json.loads(MANIFEST.read_text())
    data = HERE / "data"
    shutil.rmtree(data, ignore_errors=True); data.mkdir()
    shutil.copy(MODEL, data / "mf_model.espdl")
    for i, p in enumerate(man["batches"][k]):
        rgb = cv2.cvtColor(cv2.imread(str(USECASE / p)), cv2.COLOR_BGR2RGB)
        assert rgb.shape == (112, 112, 3), (p, rgb.shape)
        (data / f"p{i:03d}.bin").write_bytes(rgb.tobytes())
    print(f"lo {k}: {len(man['batches'][k])} anh")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--pairs", type=int, default=250)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--batch", type=int)
    a = ap.parse_args()
    if a.plan: plan(a.pairs, a.seed)
    elif a.batch is not None: write_batch(a.batch)
    else: ap.error("can --plan hoac --batch K")
