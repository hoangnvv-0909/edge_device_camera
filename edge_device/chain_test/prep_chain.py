"""Chuan bi du lieu cho chain_test: chon anh that, letterbox + chuan hoa RetinaFace, ghi data/cNN.bin.

Moi file cNN.bin = header 24 byte (int32 w, int32 h, float32 s, px, py, int32 id)
                 + int8 [224,224,3] BGR tru (104,117,123), letterbox_center, mu vao 0
                 + anh goc RGB888 (h*w*3).
SPIFFS models ~8 MB, hai model ~1.7 MB, nen mot lo chi chua vai anh (kich thuoc anh khac nhau).
Dung:  py prep_chain.py --plan [--n 40]     # chon anh, chia lo, ghi chain_manifest.json
       py prep_chain.py --batch K           # ghi data/ cho lo K (cung chep hai model)
"""
import argparse, json, shutil, struct, sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMG_DIR = ROOT / "datasets/usecase/detection/images"
LMK = ROOT / "datasets/usecase/detection/landmarks.txt"
MODELS = {"rf_model.espdl": "retinaface_mnet025_224_int8.espdl",
          "mf_model.espdl": "mobilefacenet_webface4m_int8.espdl"}
MANIFEST = HERE / "chain_manifest.json"
MAX_RGB = 700_000
BUDGET = 3_800_000  # SPIFFS 8 MB day o ~6.2 MB tong (hai model 1.7 MB + anh), de du overhead
MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)


def letterbox_center(img, size=224):  # giong scripts/retinaface/detectors.py
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
    return canvas, s, px, py


def plan(n, seed):
    names = [l.split()[0] for l in LMK.read_text().splitlines() if l and not l.startswith("#")]
    names = sorted(names)
    # chi lay anh goc <= MAX_RGB byte RGB888 (gan khung camera QVGA/VGA); anh lon hon khong nap noi SPIFFS
    names = [nm for nm in names if np.prod(cv2.imread(str(IMG_DIR / nm)).shape) <= MAX_RGB]
    rng = np.random.RandomState(seed)
    pick = [names[i] for i in rng.permutation(len(names))[:n]]
    batches, cur, size = [], [], 0
    for nm in pick:
        h, w = cv2.imread(str(IMG_DIR / nm)).shape[:2]
        sz = 24 + 224 * 224 * 3 + h * w * 3
        if cur and size + sz > BUDGET:
            batches.append(cur); cur, size = [], 0
        cur.append(nm); size += sz
    if cur: batches.append(cur)
    MANIFEST.write_text(json.dumps({"seed": seed, "batches": batches}, indent=1))
    print(len(pick), "anh,", len(batches), "lo:", [len(b) for b in batches])


def write_batch(k, data=None, models=True):
    """data: thu muc dich (mac dinh chain_test/data); models=False: khong chep model (three_models tu chep)."""
    man = json.loads(MANIFEST.read_text())
    data = Path(data) if data else HERE / "data"
    shutil.rmtree(data, ignore_errors=True); data.mkdir()
    for dst, src in (MODELS.items() if models else []):
        shutil.copy(ROOT / "models/int8" / src, data / dst)
    total = 0
    for i, nm in enumerate(man["batches"][k]):
        img = cv2.imread(str(IMG_DIR / nm))  # BGR
        canvas, s, px, py = letterbox_center(img)
        x = canvas.astype(np.float32) - MEAN
        q = np.clip(np.floor(x + 0.5), -128, 127).astype(np.int8)  # mu 0, HWC
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gid = k * 100 + i
        blob = struct.pack("<iifffi", img.shape[1], img.shape[0], s, px, py, gid) + q.tobytes() + rgb.tobytes()
        (data / f"c{i:02d}.bin").write_bytes(blob)
        total += len(blob)
    print(f"lo {k}: {len(man['batches'][k])} anh, {total // 1024} KB du lieu anh")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch", type=int)
    a = ap.parse_args()
    if a.plan: plan(a.n, a.seed)
    elif a.batch is not None: write_batch(a.batch)
    else: ap.error("can --plan hoac --batch K")
