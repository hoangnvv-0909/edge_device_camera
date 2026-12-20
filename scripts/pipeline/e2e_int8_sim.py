#!/usr/bin/env python3
"""End-to-end INT8 simulation on PC: RetinaFace 224 -> alignment -> MobileFaceNet.

Question: the INT8 RetinaFace puts 35.3% of landmarks outside NME 0.10 (FP32:
25.2%).  How much does that cost the embedding that MobileFaceNet produces?

Method.  For each held-out use-case detection image (CelebA, 1 744 images, the
256 calibration candidates of quant_retina224_v2.py are excluded) the crop is
aligned from three landmark sources: CelebA ground truth, RetinaFace FP32 and
RetinaFace INT8.  Each crop is embedded by MobileFaceNet FP32 and INT8, one
forward pass and no flip (the chip has no test-time augmentation).  The
reference is the FP32 embedding of the ground-truth crop.  There are no
identity labels in this set, so the result is an embedding-consistency number,
not a verification accuracy.

INT8 here is esp-ppq (esp32s3, 8 bit, per-tensor, power of two) run by
TorchExecutor, i.e. a simulation, not the chip.  RetinaFace uses the recipe of
the shipped file (64 use-case images, seed 42, equalization).  The shipped
MobileFaceNet calibration list (512 CASIA images) is not in this repository, so
MobileFaceNet is re-quantised with aligned use-case faces; the script checks
that against the use-case pair accuracy in results/mobilefacenet/gap_table.json.

Run (venv with onnxruntime, esp-ppq, torch):
  python e2e_int8_sim.py [--limit N] [--out results/pipeline/e2e_int8_sim.json]
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPTS = ROOT / "scripts"
USECASE = ROOT / "datasets/usecase"
RF_ONNX = ROOT / "models/fp32/retinaface_mnet025_224.onnx"
MFN_ONNX = ROOT / "models/fp32/mobilefacenet_webface4m.onnx"
REF_THRESHOLD = 0.3529  # from face_pipeline.REFERENCE_COSINE_THRESHOLD


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Alignment: same functions as face_pipeline, without its detector/recognizer imports.
import types  # noqa: E402
for _n in ("detection", "detection.detectors", "recognition", "recognition.models"):
    sys.modules[_n] = types.ModuleType(_n)
sys.modules["detection.detectors"].make_runner = None
sys.modules["recognition.models"].Embedder = None
sys.path.insert(0, str(HERE))
from face_pipeline import align_face_bgr  # noqa: E402

det = load_module("rf_detectors", SCRIPTS / "retinaface/detectors.py")
rf_data = None  # loaded after USECASE_DIR override below
import os  # noqa: E402
os.environ["USECASE_DIR"] = str(USECASE / "detection")
rf_data = load_module("rf_datasets", SCRIPTS / "retinaface/datasets.py")
mfn_metrics = load_module("mfn_metrics", SCRIPTS / "mobilefacenet/metrics.py")

from esp_ppq import QuantizationSettingFactory  # noqa: E402
from esp_ppq.api import espdl_quantize_onnx  # noqa: E402
from esp_ppq.executor import TorchExecutor  # noqa: E402

RF_MEAN = np.array([104.0, 117.0, 123.0], np.float32)
SIZE = 224
NME_FAIL = 0.10


# ----------------------------------------------------------------- RetinaFace

class RetinaOrt(det.RetinaFaceRunner):
    """RetinaFaceRunner with an injected session (ORT or esp-ppq executor)."""

    def __init__(self, sess):
        self.size = SIZE
        self.sess = sess
        self.input_name = "input" if not hasattr(sess, "get_inputs") else sess.get_inputs()[0].name
        self.priors = det._rf_priors(SIZE)


class ExecSess:
    """esp-ppq TorchExecutor with the ORT run() signature used by infer()."""

    def __init__(self, graph):
        self.ex = TorchExecutor(graph=graph, device="cpu")

    def run(self, _, feed):
        outs = [t.detach().cpu().numpy() for t in self.ex(torch.from_numpy(next(iter(feed.values()))))]
        by = {o.shape[-1]: o for o in outs}
        return [by[4], by[2], by[10]]


def rf_tensor(runner, path):
    canvas = runner.usecase_letterbox(cv2.imread(path), SIZE)[0]
    return torch.from_numpy(np.ascontiguousarray((canvas.astype(np.float32) - RF_MEAN).transpose(2, 0, 1)[None]))


def quantize_retina(samples, perm):
    probe = RetinaOrt(ort.InferenceSession(str(RF_ONNX), providers=["CPUExecutionProvider"]))
    cal = [rf_tensor(probe, samples[i]["path"]) for i in perm[:64]]
    st = QuantizationSettingFactory.espdl_setting()
    st.equalization = True
    st.equalization_setting.iterations = 10
    st.equalization_setting.value_threshold = 0.3
    st.equalization_setting.opt_level = 2
    st.equalization_setting.interested_layers = None
    return espdl_quantize_onnx(
        onnx_import_file=str(RF_ONNX), espdl_export_file=str(WORK / "retina_int8.espdl"),
        calib_dataloader=cal, calib_steps=len(cal), input_shape=[1, 3, SIZE, SIZE],
        target="esp32s3", num_of_bits=8, collate_fn=lambda b: b.to("cpu"), setting=st,
        device="cpu", error_report=False, export_test_values=False, verbose=0)


def top_landmarks(runner, img):
    dets = runner.detect(img, mode="usecase")
    if len(dets) == 0:
        return None
    return dets[int(np.argmax(dets[:, 4]))][5:15].reshape(5, 2).astype(np.float32)


def nme(pred, gt):
    iod = float(np.linalg.norm(gt[0] - gt[1]))
    return float(np.linalg.norm(pred - gt, axis=1).mean() / iod)


# ------------------------------------------------------------- MobileFaceNet

def mfn_input(imgs_rgb):
    return ((np.stack(imgs_rgb).astype(np.float32) - 127.5) / 128.0).transpose(0, 3, 1, 2)


def fixed_batch_onnx():
    g = onnx.load(str(MFN_ONNX))
    for t in list(g.graph.input) + list(g.graph.output):
        t.type.tensor_type.shape.dim[0].dim_param = "N"
    del g.graph.value_info[:]
    return g.SerializeToString()


class MfnFp32:
    def __init__(self):
        self.s = ort.InferenceSession(fixed_batch_onnx(), providers=["CPUExecutionProvider"])
        self.n = self.s.get_inputs()[0].name

    def __call__(self, x):
        return self.s.run(None, {self.n: x})[0]


class MfnInt8:
    def __init__(self, graph):
        self.ex = TorchExecutor(graph=graph, device="cpu")

    def __call__(self, x):
        out = []
        for i in range(len(x)):  # the quantised graph has a fixed batch of 1
            out.append(self.ex(torch.from_numpy(np.ascontiguousarray(x[i:i + 1])))[0].detach().cpu().numpy())
        return np.concatenate(out)


def quantize_mfn(n_calib, exclude):
    paths = sorted((USECASE / "recognition/aligned").rglob("*.jpg"))
    paths = [p for p in paths if p.relative_to(USECASE).as_posix() not in exclude]
    pick = np.random.RandomState(0).choice(len(paths), n_calib, replace=False)
    cal = [torch.from_numpy(mfn_input([cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB)])) for i in pick]
    return espdl_quantize_onnx(
        onnx_import_file=str(MFN_ONNX), espdl_export_file=str(WORK / "mfn_int8.espdl"),
        calib_dataloader=cal, calib_steps=len(cal), input_shape=[1, 3, 112, 112],
        target="esp32s3", num_of_bits=8, collate_fn=lambda b: b.to("cpu"),
        setting=QuantizationSettingFactory.espdl_setting(), device="cpu",
        error_report=False, export_test_values=False, verbose=0)


def embed(model, crops_rgb, batch=64):
    out = []
    for i in range(0, len(crops_rgb), batch):
        e = model(mfn_input(crops_rgb[i:i + batch]))
        out.append(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12))
    return np.concatenate(out)


def pair_accuracy(models, n_pairs):
    """Use-case pair accuracy on aligned faces (10-fold, as gap_table.json)."""
    rows = [l.split() for l in (USECASE / "pairs.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    rows = rows[:n_pairs]
    paths = sorted({p for a, b, _ in rows for p in (a, b)})
    idx = {p: i for i, p in enumerate(paths)}
    imgs = [cv2.cvtColor(cv2.imread(str(USECASE / p)), cv2.COLOR_BGR2RGB) for p in paths]
    pairs = np.array([[idx[a], idx[b]] for a, b, _ in rows])
    same = np.array([int(s) for _, _, s in rows], bool)
    res = {}
    for name, m in models.items():
        e = embed(m, imgs)
        cos = (e[pairs[:, 0]] * e[pairs[:, 1]]).sum(1)
        res[name] = mfn_metrics.verify_10fold(cos, same)
    return res


# ----------------------------------------------------------------------- main

def stats(cos, n_total):
    cos = np.asarray(cos)
    return {"n": int(len(cos)), "missed": int(n_total - len(cos)),
            "cos_median": round(float(np.median(cos)), 4),
            "cos_p10": round(float(np.percentile(cos, 10)), 4),
            "cos_p01": round(float(np.percentile(cos, 1)), 4),
            "below_ref_threshold": round(float((cos < REF_THRESHOLD).mean()), 4)}


def main():
    global WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="held-out images, 0 = all 1744")
    ap.add_argument("--mfn-calib", type=int, default=512)
    ap.add_argument("--val-pairs", type=int, default=1500, help="pairs for the MobileFaceNet check")
    ap.add_argument("--work", default=None, help="scratch folder for the exported .espdl (default: temp)")
    ap.add_argument("--out", default=str(ROOT / "results/pipeline/e2e_int8_sim.json"))
    a = ap.parse_args()
    WORK = Path(a.work or __import__('tempfile').mkdtemp())
    WORK.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    samples = rf_data.load_usecase()
    perm = np.random.RandomState(42).permutation(len(samples)).tolist()
    held = [samples[i] for i in perm[256:]]
    if a.limit:
        held = held[:a.limit]

    t0 = time.time()
    rf32 = RetinaOrt(ort.InferenceSession(str(RF_ONNX), providers=["CPUExecutionProvider"]))
    rf8 = RetinaOrt(ExecSess(quantize_retina(samples, perm)))
    print(f"retina quantised {time.time() - t0:.0f}s", flush=True)
    # Every aligned face is in pairs.txt, so only the pairs used by the check
    # below are kept out of the MobileFaceNet calibration set.
    rows = [l.split() for l in (USECASE / "pairs.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")][:a.val_pairs]
    exclude = {p for r in rows for p in r[:2]}
    mfn32 = MfnFp32()
    mfn8 = MfnInt8(quantize_mfn(a.mfn_calib, exclude))
    print(f"mobilefacenet quantised {time.time() - t0:.0f}s", flush=True)

    check = pair_accuracy({"fp32": mfn32, "int8": mfn8}, a.val_pairs)
    print("mfn pair check", check, flush=True)

    # landmarks from the three sources, then crops
    lm = {"gt": [], "rf_fp32": [], "rf_int8": []}
    imgs, ok = [], []
    for s in held:
        img = cv2.imread(s["path"])
        imgs.append(img)
        ok.append({"gt": s["kps"], "rf_fp32": top_landmarks(rf32, img), "rf_int8": top_landmarks(rf8, img)})
    land = {}
    for k in ("rf_fp32", "rf_int8"):
        v = [(nme(o[k], s["kps"]) if o[k] is not None else None) for o, s in zip(ok, held)]
        n_fail = sum(1 for x in v if x is None or x > NME_FAIL)
        land[k] = {"found": sum(x is not None for x in v) / len(v),
                   "failure_rate": round(n_fail / len(v), 4),
                   "nme_median": round(float(np.median([x for x in v if x is not None])), 4)}
    print("landmarks", land, flush=True)

    def crops(src):
        idx = [i for i, o in enumerate(ok) if o[src] is not None]
        return idx, [align_face_bgr(imgs[i], ok[i][src]) for i in idx]

    emb = {}
    for src in ("gt", "rf_fp32", "rf_int8"):
        idx, cr = crops(src)
        for mname, m in (("fp32", mfn32), ("int8", mfn8)):
            emb[(src, mname)] = (idx, embed(m, cr))
            print("embedded", src, mname, flush=True)

    ref_idx, ref = emb[("gt", "fp32")]
    ref_map = dict(zip(ref_idx, ref))
    own_map = {m: dict(zip(*emb[("gt", m)])) for m in ("fp32", "int8")}
    result = {"n_heldout": len(held), "landmarks": land, "mfn_pair_check": check,
              "reference": "MobileFaceNet FP32 embedding of the ground-truth-aligned crop",
              "reference_threshold": REF_THRESHOLD, "conditions": {}}
    for (src, mname), (idx, e) in emb.items():
        vs_ref = [float(e[k] @ ref_map[i]) for k, i in enumerate(idx) if i in ref_map]
        vs_own = [float(e[k] @ own_map[mname][i]) for k, i in enumerate(idx) if i in own_map[mname]]
        result["conditions"][f"landmarks={src} mfn={mname}"] = {
            "vs_fp32_gt_crop": stats(vs_ref, len(held)),
            "vs_same_mfn_gt_crop": stats(vs_own, len(held))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result["conditions"], indent=1))
    print(f"done {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
