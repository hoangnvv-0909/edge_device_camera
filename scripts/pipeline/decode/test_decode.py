#!/usr/bin/env python3
"""Compare detect_decode.c with the Python decoders on real model outputs.

Build:  gcc -O2 -std=c99 detect_decode.c decode_cli.c -o decode_cli -lm
Run (venv with onnxruntime, esp-ppq, ultralytics, torchvision):
        python test_decode.py [--n 60]

Raw outputs come from the FP32 ONNX files and from the INT8 simulation
(esp-ppq TorchExecutor), so the decoder is also exercised on quantised
outputs.  Python reference: RetinaFaceRunner.infer (scripts/retinaface) and
decode() of scripts/pico/espdet_int8_recall_by_size.py.  The reference is a numpy decoder with a stable tie-break (equal scores keep
candidate order), because INT8 outputs contain many equal scores and the
official decoders then pick among them in an unspecified order; the official
decoders are still compared and the number of differing images is reported.
On FP32 outputs the C code equals the official decoders. A detection matches
when the boxes agree within 0.05 px, scores within 1e-4 and, for Pico, the
class is equal; the lists must have the same length.
"""
import argparse
import glob
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def run_cli(exe, kind, blob, thr, nms, tmp):
    (tmp / "in.bin").write_bytes(blob)
    subprocess.run([str(exe), kind, str(tmp / "in.bin"), str(tmp / "out.txt"), str(thr), str(nms)], check=True)
    rows = [l.split() for l in (tmp / "out.txt").read_text().splitlines() if l.strip()]
    return np.array(rows, dtype=np.float64).reshape(len(rows), -1)


def worst(ref, got, cols_box, col_score, tag):
    """Return max coordinate / score difference; raises on a length mismatch."""
    if len(ref) != len(got):
        raise AssertionError(f"{tag}: {len(ref)} reference vs {len(got)} C detections")
    if len(ref) == 0:
        return 0.0, 0.0
    return (float(np.abs(ref[:, cols_box] - got[:, cols_box]).max()),
            float(np.abs(ref[:, col_score] - got[:, col_score]).max()))


def stable_order(scores):
    """Highest score first, equal scores in candidate order (what the C code does)."""
    return np.argsort(-scores, kind="stable")


def rf_reference_stable(runner, loc, cls, lms, conf, nms):
    """RetinaFaceRunner.infer arithmetic with a deterministic tie-break."""
    v0, v1 = 0.1, 0.2
    p = runner.priors
    boxes = np.concatenate((p[:, :2] + loc[:, :2] * v0 * p[:, 2:], p[:, 2:] * np.exp(loc[:, 2:] * v1)), axis=1)
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    boxes *= 224
    kps = np.concatenate([p[:, :2] + lms[:, 2 * i:2 * i + 2] * v0 * p[:, 2:] for i in range(5)], axis=1) * 224
    idx = np.where(cls[:, 1] > conf)[0]
    idx = idx[stable_order(cls[idx, 1])]
    b, s = boxes[idx], cls[idx, 1]
    areas = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    alive = np.ones(len(idx), bool)
    keep = []
    for i in range(len(idx)):
        if not alive[i]:
            continue
        keep.append(i)
        xx1 = np.maximum(b[i, 0], b[:, 0]); yy1 = np.maximum(b[i, 1], b[:, 1])
        xx2 = np.minimum(b[i, 2], b[:, 2]); yy2 = np.minimum(b[i, 3], b[:, 3])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        alive &= ~((inter / (areas[i] + areas - inter) > nms) & (np.arange(len(idx)) > i))
    keep = np.array(keep[:750], int)
    return np.hstack([b[keep], s[keep, None], kps[idx][keep]]).astype(np.float32)


def pico_reference_stable(pico, o, conf, iou):
    feats = [torch.as_tensor(o[i]) for i in (0, 2, 4)]
    anc, st = pico.make_anchors(feats, [8., 16., 32.], 0.5)
    box = torch.cat([torch.as_tensor(o[2 * i]).reshape(1, 4, -1) for i in range(3)], -1)
    sc = torch.cat([torch.as_tensor(o[2 * i + 1]).reshape(1, 2, -1) for i in range(3)], -1).sigmoid()
    xyxy = (pico.dist2bbox(box, anc.T.unsqueeze(0), xywh=False, dim=1) * st.T.unsqueeze(0))[0].T.numpy()
    scT = sc[0].T.numpy()  # (anchors, classes), candidate order = anchor, then class
    ai, ci = np.nonzero(scT > conf)
    s = scT[ai, ci]
    order = stable_order(s)
    ai, ci, s = ai[order], ci[order], s[order]
    b = xyxy[ai]
    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    alive = np.ones(len(s), bool)
    keep = []
    for i in range(len(s)):
        if not alive[i]:
            continue
        keep.append(i)
        xx1 = np.maximum(b[i, 0], b[:, 0]); yy1 = np.maximum(b[i, 1], b[:, 1])
        xx2 = np.minimum(b[i, 2], b[:, 2]); yy2 = np.minimum(b[i, 3], b[:, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        alive &= ~((inter / (areas[i] + areas - inter) > iou) & (ci == ci[i]) & (np.arange(len(s)) > i))
    keep = np.array(keep[:100], int)
    return np.column_stack([b[keep], s[keep], ci[keep]]) if len(keep) else np.zeros((0, 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--exe", default=str(HERE / "decode_cli"))
    a = ap.parse_args()
    exe = Path(a.exe)
    if not exe.exists() and exe.with_suffix(".exe").exists():
        exe = exe.with_suffix(".exe")

    # ---- RetinaFace
    import os
    os.environ["USECASE_DIR"] = str(ROOT / "datasets/usecase/detection")
    det = load_module("rf_detectors", ROOT / "scripts/retinaface/detectors.py")
    rf_data = load_module("rf_datasets", ROOT / "scripts/retinaface/datasets.py")
    sys.path.insert(0, str(ROOT / "scripts/pipeline"))
    # reuse the quantiser of e2e_int8_sim (importing it does not run main)
    spec = importlib.util.spec_from_file_location("e2e_int8_sim", ROOT / "scripts/pipeline/e2e_int8_sim.py")
    e2e = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2e)
    e2e.WORK = Path(tempfile.mkdtemp())

    samples = rf_data.load_usecase()
    perm = np.random.RandomState(42).permutation(len(samples)).tolist()
    rf32 = e2e.RetinaOrt(ort.InferenceSession(str(e2e.RF_ONNX), providers=["CPUExecutionProvider"]))
    rf8 = e2e.RetinaOrt(e2e.ExecSess(e2e.quantize_retina(samples, perm)))
    results = {}
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for name, runner in (("retinaface_fp32", rf32), ("retinaface_int8", rf8)):
            wb, ws, bad, tie_only = 0.0, 0.0, 0, 0
            for s in [samples[i] for i in perm[256:256 + a.n]]:
                canvas = runner.usecase_letterbox(cv2.imread(s["path"]), 224)[0]
                x = (canvas.astype(np.float32) - runner.MEAN).transpose(2, 0, 1)[None]
                loc, cls, lms = (np.asarray(o[0], np.float32) for o in runner.sess.run(None, {runner.input_name: x}))
                ref_official = runner.infer(canvas, 0.5, 0.4)
                ref = rf_reference_stable(runner, loc, cls, lms, 0.5, 0.4)
                blob = loc.tobytes() + cls.tobytes() + lms.tobytes()
                got = run_cli(exe, "rf", blob, 0.5, 0.4, tmp)
                cols = [0, 1, 2, 3] + list(range(5, 15))
                try:
                    b, sc = worst(ref, got, cols, 4, name)
                except AssertionError as e:
                    bad += 1
                    print(e)
                    continue
                wb, ws = max(wb, b), max(ws, sc)
                if len(ref_official) != len(got) or (len(got) and np.abs(ref_official[:, cols] - got[:, cols]).max() > 0.05):
                    tie_only += 1
            results[name] = {"images": a.n, "length_mismatch": bad, "max_coord_diff_px": round(wb, 5),
                             "max_score_diff": ws, "images_differing_from_official_decoder": tie_only}

    # ---- Pico
    pico = load_module("pico_eval", ROOT / "scripts/pico/espdet_int8_recall_by_size.py")
    import esp_ppq  # noqa: F401
    ref_json = json.load(open(pico.REF))
    cal_files = [str(pico.DATA / "train/images" / n) for n in ref_json["calib_files"]]
    cal = [torch.from_numpy(pico.load(f)[0]).float()[None] / 255 for f in cal_files]
    st = pico.QuantizationSettingFactory.espdl_setting()
    st.equalization = True
    st.equalization_setting.iterations = 10
    st.equalization_setting.value_threshold = 0.3
    st.equalization_setting.opt_level = 2
    st.equalization_setting.interested_layers = None
    g = pico.espdl_quantize_onnx(onnx_import_file=str(pico.ONNX), espdl_export_file=str(e2e.WORK / "pico.espdl"),
                                 calib_dataloader=cal, calib_steps=len(cal), input_shape=[1, 3, 224, 224],
                                 target="esp32s3", num_of_bits=8, collate_fn=lambda b: b.to("cpu"), setting=st,
                                 device="cpu", error_report=False, export_test_values=False, verbose=0)
    sess = ort.InferenceSession(str(pico.ONNX), providers=["CPUExecutionProvider"])
    ex = pico.TorchExecutor(graph=g, device="cpu")
    files = sorted(glob.glob(str(pico.DATA / "test/images/*.jpg")))[:a.n]
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for name, run in (("pico_fp32", lambda xb: sess.run(None, {"images": xb.numpy()})),
                          ("pico_int8", lambda xb: [o.detach().cpu().numpy() for o in ex(xb)])):
            for conf in (0.25, 0.001):
                wb, ws, bad, ncls, tie_only = 0.0, 0.0, 0, 0, 0
                for f in files:
                    x, _ = pico.load(f)
                    o = run(torch.from_numpy(x).float()[None] / 255)
                    pb, ps, pc = pico.decode(o, conf=conf, iou=0.6)
                    ref_official = np.column_stack([pb, ps, pc]) if len(pb) else np.zeros((0, 6))
                    ref = pico_reference_stable(pico, o, conf, 0.6)
                    blob = b"".join(np.ascontiguousarray(np.asarray(o[i])[0].transpose(1, 2, 0), np.float32).tobytes()
                                    for i in range(6))
                    got = run_cli(exe, "pico", blob, conf, 0.6, tmp)
                    try:
                        b, sc = worst(ref, got, [0, 1, 2, 3], 4, name)
                    except AssertionError as e:
                        bad += 1
                        print(e)
                        continue
                    if len(ref):
                        ncls += int((ref[:, 5] != got[:, 5]).sum())
                    wb, ws = max(wb, b), max(ws, sc)
                    if len(ref_official) != len(got) or (len(got) and (
                            np.abs(ref_official[:, :5] - got[:, :5]).max() > 0.05 or (ref_official[:, 5] != got[:, 5]).any())):
                        tie_only += 1
                results[f"{name}_conf{conf}"] = {"images": len(files), "length_mismatch": bad,
                                                 "class_mismatch": ncls, "max_coord_diff_px": round(wb, 5),
                                                 "max_score_diff": ws,
                                                 "images_differing_from_official_decoder": tie_only}
    print(json.dumps(results, indent=1))
    ok = all(r["length_mismatch"] == 0 and r.get("class_mismatch", 0) == 0 and r["max_coord_diff_px"] < 0.05
             and r["max_score_diff"] < 1e-4 for r in results.values())
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
