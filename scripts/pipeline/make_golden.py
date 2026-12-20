#!/usr/bin/env python3
"""Reference vectors for the first run on the board: board/golden/.

For three fixed images per model this writes the exact int8 tensor the chip
must be fed (NHWC, quantised with the input exponent of the shipped file) and
the outputs of the INT8 simulation and of FP32, as float32 in the chip layout
(NHWC), plus a manifest with tensor names, shapes, dtypes, and exponents read
from the shipped .espdl files.

Read this before comparing against the chip:
  * The shipped .espdl files carry no test values, and esp-ppq cannot load an
    .espdl back.  The INT8 reference is therefore a re-quantisation of the ONNX
    with the recorded recipe (RetinaFace, Pico), or with substitute calibration
    images (MobileFaceNet; the original CASIA list is not available).  It is
    close to the shipped file, not bit-identical.  Compare the chip with
    tolerance, and use the FP32 outputs as a second reference.
  * Each case checks that feeding the quantised input to the simulator gives the
    same output as feeding it the float input.  That confirms the input
    quantisation written here (including MobileFaceNet q = v - 127, ties up)
    agrees with esp-ppq.

usage (venv with esp-ppq, onnxruntime, ultralytics, torchvision):
  python make_golden.py [--out board/golden]
"""
import argparse
import hashlib
import importlib.util
import json
import struct
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


e2e = load_module("e2e_int8_sim", HERE / "e2e_int8_sim.py")
pico = load_module("pico_eval", ROOT / "scripts/pico/espdet_int8_recall_by_size.py")
from esp_ppq.parser.espdl.FlatBuffers.Dl.Model import Model, ModelT  # noqa: E402

SHIPPED = {
    "retinaface": ROOT / "models/int8/retinaface_mnet025_224_int8.espdl",
    "mobilefacenet": ROOT / "models/int8/mobilefacenet_webface4m_int8.espdl",
    "pico": ROOT / "models/int8/espdet_pico_224_phone_head_int8.espdl",
}
DTYPE = {1: "FLOAT", 3: "INT8", 5: "INT16", 6: "INT32", 7: "INT64"}


def s(b):
    return b.decode() if isinstance(b, bytes) else b


def interface(path):
    """Input and output tensors of a shipped file: name, shape, dtype, exponent."""
    buf = path.read_bytes()
    mode, size = struct.unpack_from("<II", buf, 4)
    g = ModelT.InitFromObj(Model.GetRootAs(buf[16:16 + size], 0)).graph

    def info(v):
        tt = v.valueInfoType.value
        return {"name": s(v.name), "shape": [int(d.value.dimValue) for d in tt.shape.dim],
                "dtype": DTYPE.get(int(tt.elemType), str(int(tt.elemType))),
                "exponent": int(v.exponents[0]) if v.exponents is not None and len(v.exponents) else None}
    return {"sha256": hashlib.sha256(buf).hexdigest(), "inputs": [info(v) for v in g.input],
            "outputs": [info(v) for v in g.output]}


def quant_input(x, exp):
    """float -> int8 as the simulator does for esp32s3: round half up, clip."""
    return np.clip(np.floor(x * 2.0 ** (-exp) + 0.5), -128, 127).astype(np.int8)


def dequant(q, exp):
    return q.astype(np.float32) * np.float32(2.0 ** exp)


def save(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(arr).tofile(path)
    return path.name


def cos(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "board/golden"))
    a = ap.parse_args()
    out = Path(a.out)
    e2e.WORK = Path(tempfile.mkdtemp())
    torch.set_num_threads(4)
    manifest = {"note": "INT8 reference = re-quantised simulation, not bit-identical to the shipped files; see make_golden.py",
                "layout": "all tensors NHWC row-major, float32 files little endian, int8 files raw",
                "models": {}}

    # ------------------------------------------------------------ RetinaFace
    samples = e2e.rf_data.load_usecase()
    perm = np.random.RandomState(42).permutation(len(samples)).tolist()
    ex8 = e2e.TorchExecutor(graph=e2e.quantize_retina(samples, perm), device="cpu")
    fp = e2e.RetinaOrt(e2e.ort.InferenceSession(str(e2e.RF_ONNX), providers=["CPUExecutionProvider"]))
    iface = interface(SHIPPED["retinaface"])
    in_exp = iface["inputs"][0]["exponent"]
    cases = []
    for k, i in enumerate(perm[256:259]):
        smp = samples[i]
        canvas = fp.usecase_letterbox(cv2.imread(smp["path"]), 224)[0]
        x = ((canvas.astype(np.float32) - fp.MEAN).transpose(2, 0, 1)[None]).copy()  # BGR, mean removed
        q = quant_input(x, in_exp)
        ref = [t.detach().cpu().numpy() for t in ex8(torch.from_numpy(x))]
        via_q = [t.detach().cpu().numpy() for t in ex8(torch.from_numpy(dequant(q, in_exp)))]
        same = all(np.array_equal(p, r) for p, r in zip(ref, via_q))
        loc, cls, lms = (np.asarray(o, np.float32) for o in fp.sess.run(None, {fp.input_name: x}))
        by = {o.shape[-1]: o for o in ref}  # sim: 4 loc, 2 conf, 10 landmarks
        d = f"retinaface/case{k}"
        files = {"input_int8": save(out / d / "input_int8.bin", q.transpose(0, 2, 3, 1)),
                 "sim_output0_loc": save(out / d / "sim_output0_loc.bin", by[4]),
                 "sim_592_landmarks": save(out / d / "sim_592_landmarks.bin", by[10]),
                 "sim_593_conf": save(out / d / "sim_593_conf.bin", by[2]),
                 "fp32_output0_loc": save(out / d / "fp32_output0_loc.bin", loc),
                 "fp32_592_landmarks": save(out / d / "fp32_592_landmarks.bin", lms),
                 "fp32_593_conf": save(out / d / "fp32_593_conf.bin", cls)}
        rf8 = e2e.RetinaOrt(e2e.ExecSess.__new__(e2e.ExecSess))
        rf8.sess.ex = ex8
        dets = {"int8_sim": rf8.infer(canvas, 0.5, 0.4)[:3].round(3).tolist(),
                "fp32": fp.infer(canvas, 0.5, 0.4)[:3].round(3).tolist()}
        cases.append({"source": smp["name"], "dir": d, "files": files,
                      "quantised_input_reproduces_simulator": bool(same),
                      "cosine_sim_vs_fp32": {"loc": cos(by[4], loc), "landmarks": cos(by[10], lms), "conf": cos(by[2], cls)},
                      "detections_top3_xyxy_score_kps_in_224_canvas": dets})
        print("retinaface", k, "input reproduces simulator:", same, flush=True)
    manifest["models"]["retinaface"] = {
        "file": SHIPPED["retinaface"].name, "interface": iface,
        "input_preprocess": "BGR, minus (104,117,123), letterbox centre gray-114 canvas 224; q = floor(x * 2^-exp + 0.5)",
        "output_order_note": "chip order is output0 (loc, int8), 592 (landmarks, int8), 593 (conf, FLOAT32 softmax); pass loc, conf, lms to rf_decode",
        "cases": cases}

    # --------------------------------------------------------- MobileFaceNet
    exclude = set()
    mfn32 = e2e.MfnFp32()
    mfn8 = e2e.MfnInt8(e2e.quantize_mfn(512, exclude))
    iface = interface(SHIPPED["mobilefacenet"])
    in_exp, out_exp = iface["inputs"][0]["exponent"], iface["outputs"][0]["exponent"]
    rows = [l.split() for l in (e2e.USECASE / "pairs.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    cases = []
    for k, rel in enumerate([rows[0][0], rows[0][1], rows[1][0]]):
        rgb = cv2.cvtColor(cv2.imread(str(e2e.USECASE / rel)), cv2.COLOR_BGR2RGB)
        x = e2e.mfn_input([rgb])  # (v - 127.5) / 128, NCHW RGB
        q = quant_input(x, in_exp)
        e8 = mfn8(x)
        e8q = mfn8(dequant(q, in_exp))
        e32 = mfn32(x)
        d = f"mobilefacenet/case{k}"
        files = {"input_int8": save(out / d / "input_int8.bin", q.transpose(0, 2, 3, 1)),
                 "sim_embedding": save(out / d / "sim_embedding.bin", e8.astype(np.float32)),
                 "fp32_embedding": save(out / d / "fp32_embedding.bin", e32.astype(np.float32))}
        cases.append({"source": rel, "dir": d, "files": files,
                      "quantised_input_reproduces_simulator": bool(np.array_equal(e8, e8q)),
                      "cosine_sim_vs_fp32": cos(e8, e32),
                      "q_equals_clip_pixel_minus_127": bool(np.array_equal(q[0].astype(int), np.clip(rgb.transpose(2, 0, 1).astype(int) - 127, -128, 127)))})
        print("mobilefacenet", k, cases[-1]["quantised_input_reproduces_simulator"], cases[-1]["q_equals_clip_pixel_minus_127"], flush=True)
    cos_pairs = {}
    for (i, j) in ((0, 1), (0, 2)):
        a_ = np.fromfile(out / f"mobilefacenet/case{i}/sim_embedding.bin", np.float32)
        b_ = np.fromfile(out / f"mobilefacenet/case{j}/sim_embedding.bin", np.float32)
        cos_pairs[f"case{i}_vs_case{j}"] = cos(a_, b_)
    manifest["models"]["mobilefacenet"] = {
        "file": SHIPPED["mobilefacenet"].name, "interface": iface,
        "input_preprocess": "RGB 112x112 aligned face, x = (v - 127.5) / 128, exponent -7, so q = min(v - 127, 127) (ties up; v = 255 saturates)",
        "output": f"embedding int8 exponent {out_exp}: float = q * 2^{out_exp}; compare the unit-normalised vectors",
        "sim_embedding_cosine_between_cases": cos_pairs, "cases": cases,
        "caveat": "simulation uses substitute calibration images, so agreement with the chip is expected to be looser than for the other two models"}

    # ------------------------------------------------------------------ Pico
    ref_json = json.load(open(pico.REF))
    cal = [torch.from_numpy(pico.load(str(pico.DATA / "train/images" / n))[0]).float()[None] / 255
           for n in ref_json["calib_files"]]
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
    ex8 = pico.TorchExecutor(graph=g, device="cpu")
    sess = pico.ort.InferenceSession(str(pico.ONNX), providers=["CPUExecutionProvider"])
    iface = interface(SHIPPED["pico"])
    in_exp = iface["inputs"][0]["exponent"]
    files_all = sorted((pico.DATA / "test/images").glob("*.jpg"))
    cases = []
    for k, f in enumerate([files_all[0], files_all[100], files_all[200]]):
        xu8, _ = pico.load(str(f))
        x = torch.from_numpy(xu8).float()[None] / 255  # RGB CHW
        q = quant_input(x.numpy(), in_exp)
        ref = [t.detach().cpu().numpy() for t in ex8(x)]
        via_q = [t.detach().cpu().numpy() for t in ex8(torch.from_numpy(dequant(q, in_exp)))]
        fp32 = [np.asarray(o) for o in sess.run(None, {"images": x.numpy()})]
        d = f"pico/case{k}"
        files = {"input_int8": save(out / d / "input_int8.bin", q.transpose(0, 2, 3, 1))}
        coss = {}
        for kind, outs in (("sim", ref), ("fp32", fp32)):
            for o in outs:
                name = ("box" if o.shape[1] == 4 else "score") + str({28: 0, 14: 1, 7: 2}[o.shape[-1]])
                files[f"{kind}_{name}"] = save(out / d / f"{kind}_{name}.bin", o.transpose(0, 2, 3, 1).astype(np.float32))
                if kind == "sim":
                    coss[name] = cos(o, [p for p in fp32 if p.shape == o.shape][0])
        pb, ps, pc = pico.decode(ref, conf=0.25, iou=0.6)
        pb32, ps32, pc32 = pico.decode(fp32, conf=0.25, iou=0.6)
        cases.append({"source": f.name, "dir": d, "files": files,
                      "quantised_input_reproduces_simulator": all(np.array_equal(p, r) for p, r in zip(ref, via_q)),
                      "cosine_sim_vs_fp32": coss,
                      "detections_conf0.25_xyxy_score_cls_in_224_input": {
                          "int8_sim": np.column_stack([pb, ps, pc]).round(3).tolist() if len(pb) else [],
                          "fp32": np.column_stack([pb32, ps32, pc32]).round(3).tolist() if len(pb32) else []}})
        print("pico", k, cases[-1]["quantised_input_reproduces_simulator"], flush=True)
    manifest["models"]["pico"] = {
        "file": SHIPPED["pico"].name, "interface": iface,
        "input_preprocess": "RGB, letterbox 224 centre, v/255, exponent -7; q = floor(x * 2^7 + 0.5)",
        "output_note": "six int8 outputs, each float = q * 2^exponent of that tensor; scores are logits (sigmoid applied in pico_decode); exponents per output are in the interface",
        "cases": cases}

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    bad = [(m, c["source"]) for m, v in manifest["models"].items() for c in v["cases"]
           if not c["quantised_input_reproduces_simulator"]]
    print("manifest written to", out / "manifest.json", "| inputs not reproducing simulator:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
