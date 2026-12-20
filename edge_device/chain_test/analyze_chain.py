"""Phan tich ket qua chain_test: doc log serial (dong CHAIN,...), doi chieu voi PC.

Voi moi anh:
  crc_match    : crop 112x112 tu C tren chip == crop Python (cv2.warpAffine) tu CUNG landmark (hex float chinh xac)
  cos_same     : cosine(embedding INT8 tren chip, embedding FP32 cua crop Python cung landmark)
  cos_gt       : cosine(embedding chip, embedding FP32 cua crop can bang landmark CelebA)
  cos_lm       : cosine(FP32 crop chip-landmark, FP32 crop CelebA)  -> chi anh huong cua landmark RetinaFace INT8
  nme          : sai so landmark RetinaFace tren chip so voi CelebA (chuan hoa theo khoang cach hai mat)
Khong co mo phong INT8 (esp-ppq khong co trong moi truong nay), nen khong so duoc voi embedding INT8 mo phong.
Dung: py analyze_chain.py logs/chain_batch*.log
"""
import json, re, sys, types, zlib
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(Path.home() / "AppData/Local/Temp/onnxlib"))
import onnxruntime as ort  # noqa: E402

for n in ("detection", "detection.detectors", "recognition", "recognition.models"):
    sys.modules[n] = types.ModuleType(n)
sys.modules["detection.detectors"].make_runner = None
sys.modules["recognition.models"].Embedder = None
sys.path.insert(0, str(ROOT / "scripts/pipeline"))
from face_pipeline import align_face_bgr  # noqa: E402

IMG_DIR = ROOT / "datasets/usecase/detection/images"
THR = 0.3529
manifest = json.loads((HERE / "chain_manifest.json").read_text())
names = {k * 100 + i: nm for k, b in enumerate(manifest["batches"]) for i, nm in enumerate(b)}
gt = {}
for l in (ROOT / "datasets/usecase/detection/landmarks.txt").read_text().splitlines():
    if l and not l.startswith("#"):
        p = l.split(); gt[p[0]] = np.array(p[1:11], np.float32).reshape(5, 2)

sess = ort.InferenceSession(str(ROOT / "models/fp32/mobilefacenet_webface4m.onnx"), providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name


def emb_fp32(crop_rgb):
    x = ((crop_rgb.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
    e = sess.run(None, {inp: x})[0].reshape(-1)
    return e / (np.linalg.norm(e) + 1e-12)


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


rows, nodet = [], []
for path in sorted(sys.argv[1:]):
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        i = line.find("CHAIN,")
        if i < 0 or line.startswith("CHAIN_DONE", i):
            continue
        f = line[i:].strip().split(",")
        gid = int(f[1])
        if len(f) < 5 or f[3] in ("nodet", "alignfail") or f[2] == "readfail":
            nodet.append((gid, names.get(gid), f[3] if len(f) > 3 else f[2])); continue
        score, w, h, crc = float(f[3]), int(f[4]), int(f[5]), int(f[6], 16)
        lm = np.array([float.fromhex(x) for x in f[7:17]], np.float32).reshape(5, 2)
        e0 = f.index("E"); t0 = f.index("T")
        emb = np.array([int(x) for x in f[e0 + 1:t0]], np.float32) * 2.0 ** -8
        ms = [float(x) for x in f[t0 + 1:t0 + 5]]
        nm = names[gid]
        img = cv2.imread(str(IMG_DIR / nm))
        crop = align_face_bgr(img, lm)
        crop_gt = align_face_bgr(img, gt[nm])
        e_same, e_gt = emb_fp32(crop), emb_fp32(crop_gt)
        iod = float(np.linalg.norm(gt[nm][0] - gt[nm][1]))
        rows.append({"id": gid, "name": nm, "score": score,
                     "crc_match": zlib.crc32(crop.tobytes()) == crc,
                     "cos_same": cosine(emb, e_same), "cos_gt": cosine(emb, e_gt), "cos_lm": cosine(e_same, e_gt),
                     "nme": float(np.linalg.norm(lm - gt[nm], axis=1).mean() / iod),
                     "ms_rf": ms[0], "ms_dec": ms[1], "ms_align": ms[2], "ms_mf": ms[3]})


def stat(key):
    v = np.array([r[key] for r in rows])
    return {"median": round(float(np.median(v)), 4), "p10": round(float(np.percentile(v, 10)), 4),
            "min": round(float(v.min()), 4), "mean": round(float(v.mean()), 4)}


summary = {"n_found": len(rows), "n_nodet_or_fail": len(nodet), "nodet": nodet,
           "crc_match": f"{sum(r['crc_match'] for r in rows)}/{len(rows)}",
           "below_thr_cos_gt": sum(r["cos_gt"] < THR for r in rows),
           **{k: stat(k) for k in ("cos_same", "cos_gt", "cos_lm", "nme", "ms_rf", "ms_dec", "ms_align", "ms_mf")}}
out = ROOT / "results/chain_test"
out.mkdir(parents=True, exist_ok=True)
(out / "summary.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
print(json.dumps(summary, indent=1, ensure_ascii=False))
bad = [r for r in rows if not r["crc_match"] or r["cos_same"] < 0.9]
print("anh dang ngo:", [(r["name"], r["crc_match"], round(r["cos_same"], 3)) for r in bad])
