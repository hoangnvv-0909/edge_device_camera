"""Do do chinh xac xac minh cua MobileFaceNet INT8 tren chip, tren cac cap da can cua use-case.
So voi FP32 (onnxruntime) tren CUNG cac cap va cung mot lan chay (khong lat anh).
Dung: py analyze_pairs.py logs/pair_batch*.log
"""
import importlib.util, json, sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(Path.home() / "AppData/Local/Temp/onnxlib"))
import onnxruntime as ort  # noqa: E402

spec = importlib.util.spec_from_file_location("mfn_metrics", ROOT / "scripts/mobilefacenet/metrics.py")
metrics = importlib.util.module_from_spec(spec); spec.loader.exec_module(metrics)

args = sys.argv[1:]
mf = "pair_manifest.json"
if args and args[0] == "--manifest":
    mf, args = args[1], args[2:]
man = json.loads((HERE / mf).read_text())
names = {(k, i): p for k, b in enumerate(man["batches"]) for i, p in enumerate(b)}
chip = {}
for path in sorted(args, key=lambda s: int(Path(s).stem.replace("pair_batch", ""))):
    k = int(Path(path).stem.replace("pair_batch", ""))
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        i = line.find("EMB,")
        if i < 0: continue
        f = line[i:].strip().split(",")
        if len(f) != 130 or f[2] == "readfail": continue
        v = np.array([int(x) for x in f[2:]], np.float32) * 2.0 ** -8
        chip[names[(k, int(f[1]))]] = v / (np.linalg.norm(v) + 1e-12)

sess = ort.InferenceSession(str(ROOT / "models/fp32/mobilefacenet_webface4m.onnx"), providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name


def fp32(path):
    rgb = cv2.cvtColor(cv2.imread(str(ROOT / "datasets/usecase" / path)), cv2.COLOR_BGR2RGB)
    e = sess.run(None, {inp: ((rgb.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]})[0].reshape(-1)
    return e / (np.linalg.norm(e) + 1e-12)


pairs = [r for r in man["pairs"] if r[0] in chip and r[1] in chip]
missing = len(man["pairs"]) - len(pairs)
imgs = sorted({p for a, b, _ in pairs for p in (a, b)})
ref = {p: fp32(p) for p in imgs}
issame = np.array([r[2] == "1" for r in pairs])
cc = np.array([chip[a] @ chip[b] for a, b, _ in pairs])
cf = np.array([ref[a] @ ref[b] for a, b, _ in pairs])
per_img = np.array([chip[p] @ ref[p] for p in imgs])
res = {"n_pairs": len(pairs), "pairs_missing_embeddings": missing, "n_images": len(imgs),
       "chip_int8": metrics.evaluate(cc, issame), "fp32": metrics.evaluate(cf, issame),
       "acc_at_ref_threshold_0.3529": {"chip": round(float(np.mean((cc > 0.3529) == issame)), 4),
                                       "fp32": round(float(np.mean((cf > 0.3529) == issame)), 4)},
       "chip_vs_fp32_embedding_cosine": {"median": round(float(np.median(per_img)), 4),
                                         "p10": round(float(np.percentile(per_img, 10)), 4),
                                         "min": round(float(per_img.min()), 4)},
       "pair_cosine_chip_minus_fp32": {"median": round(float(np.median(cc - cf)), 4),
                                       "std": round(float(np.std(cc - cf)), 4)}}
# sai so chuan nhi thuc cua do chinh xac (cho do tin cay)
for k in ("chip_int8", "fp32"):
    a = res[k]["acc"]; res[k]["acc_binomial_se"] = round(float(np.sqrt(a * (1 - a) / len(pairs))), 4)
out = ROOT / "results/pair_test"; out.mkdir(parents=True, exist_ok=True)
(out / ("summary.json" if len(pairs) == 250 else f"summary_{len(pairs)}pairs.json")).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
