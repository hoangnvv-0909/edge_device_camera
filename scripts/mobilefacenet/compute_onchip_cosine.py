#!/usr/bin/env python3
"""c2_quant/compute_onchip_cosine.py — D3: chip-vs-desktop embedding cosine.

Per CLAUDE.md §4 (never simulate/extrapolate hardware results): this script
computes the DESKTOP side unconditionally (ESP-PPQ-simulated INT8 + FP32
embeddings for the same 100 fixed images D3 embeds in firmware), but the
ON-CHIP side only exists once a human pastes a real serial capture. Until
then, c2_quant/onchip_cosine.json is written with
`"status": "pending_hardware"` and no chip numbers — never a placeholder
number, never an estimate.

Usage
-----
1. (desktop only, no board needed) sanity-check the desktop references:
     source /mnt/ruok/venvlinux/bin/activate
     python c2_quant/compute_onchip_cosine.py --desktop-only

2. 🧑‍🔧 Human: flash + capture (see firmware/D3_README.md), save the serial
   log to a file, e.g. firmware/d3_capture.log, then:
     python c2_quant/compute_onchip_cosine.py --capture firmware/d3_capture.log

   This parses every `BENCH_D3_EMB,<idx>,<128 floats>` line, matches idx to
   the manifest's image order, computes per-image cosine vs the desktop
   ESP-PPQ-sim INT8 embedding AND vs the FP32 embedding, and writes the
   final c2_quant/onchip_cosine.json (mean/min cosine, both comparisons,
   per-image flags for cosine < 0.995).

What "desktop ESP-PPQ-simulated INT8" means here: the SAME recipe as
c2_quant/run_int8_battery.py — re-quantize a COPY of the winner ONNX with
esp_ppq.api.espdl_quantize_onnx (per-tensor, symmetric, power-of-two, INT8,
target esp32s3, calib = protocol/calibration_list.txt) and run the returned
BaseGraph through esp_ppq.executor.TorchExecutor — bit-faithful to the
deployed .espdl. This is NOT the same object as the on-chip run, so a
mismatch between the two is exactly what this script is checking for.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from training.export_model import load_calibration  # noqa: E402
from training.models import build                     # noqa: E402

D3_DIR = os.path.join(ROOT, "firmware", "src", "models", "d3")
MANIFEST_PATH = os.path.join(D3_DIR, "d3_manifest.json")
WINNER_ONNX = os.path.join(ROOT, "training", "c2a", "mobilefacenet_webface4m",
                           "mobilefacenet_webface4m.onnx")
WINNER_CKPT = os.path.join(ROOT, "training", "c2a", "mobilefacenet_webface4m",
                           "epoch_27.pt")   # PROTOCOL final_battery checkpoint
WINNER_MODEL_NAME = "mobilefacenet"

WORK = os.path.join(ROOT, "c2_quant", "d3_onchip")
OUT_JSON = os.path.join(ROOT, "c2_quant", "onchip_cosine.json")
OUT_FIG = os.path.join(ROOT, "c2_quant", "onchip_cosine.png")

COSINE_FLAG_THRESHOLD = 0.995


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest():
    if not os.path.exists(MANIFEST_PATH):
        print(f"ERROR: {MANIFEST_PATH} not found. Run "
              f"firmware/src/models/d3/prepare_d3_images.py first.",
              file=sys.stderr)
        sys.exit(1)
    with open(MANIFEST_PATH) as f:
        return json.load(f)


def load_d3_images_fp32(manifest):
    """Return (N,3,112,112) float32 tensor, PROTOCOL preprocessing applied,
    in the EXACT order the firmware embedded them (manifest['images'])."""
    imgs = []
    for rel in manifest["images"]:
        p = os.path.join(ROOT, rel)
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        imgs.append((img.astype(np.float32) - 127.5) / 128.0)
    arr = np.stack(imgs).transpose(0, 3, 1, 2)  # NHWC -> NCHW
    return torch.from_numpy(arr)


def desktop_int8_sim_embeddings(x, device="cpu"):
    """Quantize a COPY of the winner ONNX (never the original — same
    safety convention as run_int8_battery.py) and run x through the
    bit-faithful TorchExecutor. Returns (N,128) numpy, L2-normalized."""
    import shutil
    from esp_ppq.api import espdl_quantize_onnx
    from esp_ppq.executor import TorchExecutor

    os.makedirs(WORK, exist_ok=True)
    onnx_copy = os.path.join(WORK, "mobilefacenet_webface4m.onnx")
    espdl_out = os.path.join(WORK, "mobilefacenet_webface4m.espdl")
    shutil.copy2(WINNER_ONNX, onnx_copy)

    calib = load_calibration()
    graph = espdl_quantize_onnx(
        onnx_import_file=onnx_copy, espdl_export_file=espdl_out,
        calib_dataloader=calib, calib_steps=len(calib),
        input_shape=[1, 3, 112, 112], target="esp32s3", num_of_bits=8,
        collate_fn=lambda b: b.to(device), device=device, verbose=0)
    executor = TorchExecutor(graph, device=device)

    with torch.no_grad():
        out = executor.forward(x.to(device))[0]
    emb = out.cpu().numpy()
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    return emb, espdl_out


def desktop_fp32_embeddings(x, device="cpu"):
    model = build(WINNER_MODEL_NAME).to(device).eval()
    ck = torch.load(WINNER_CKPT, map_location=device, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd)
    with torch.no_grad():
        emb = model(x.to(device)).cpu().numpy()
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    return emb


def parse_capture(path):
    """Parse a pasted/saved serial log. Returns dict idx -> np.array(128,)."""
    embs = {}
    pat = re.compile(r"^BENCH_D3_EMB,(\d+),(.*)$")
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            m = pat.match(line)
            if not m:
                continue
            idx = int(m.group(1))
            vals = [float(v) for v in m.group(2).split(",")]
            embs[idx] = np.array(vals, dtype=np.float64)
    return embs


def cosine(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", help="path to the saved/pasted serial log "
                    "containing BENCH_D3_EMB lines (from the real board)")
    ap.add_argument("--desktop-only", action="store_true",
                    help="only compute + cache the desktop references, "
                    "do not require a capture (writes pending_hardware json)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    manifest = load_manifest()
    n = manifest["n_images"]
    print(f"[d3-cosine] manifest: {n} images, espdl sha256="
          f"{manifest['espdl_sha256'][:16]}...")

    # Verify the winner .espdl embedded in firmware still matches the
    # current training/c2a winner (catches a stale prepare_d3_images.py run
    # if the winner model was re-exported after D3 images were staged).
    current_sha = sha256_of(os.path.join(
        ROOT, "training", "c2a", "mobilefacenet_webface4m",
        "mobilefacenet_webface4m.espdl"))
    if current_sha != manifest["espdl_sha256"]:
        print("WARNING: current winner .espdl sha256 differs from the "
              "manifest's — re-run prepare_d3_images.py and reflash before "
              "trusting this comparison.", file=sys.stderr)

    x = load_d3_images_fp32(manifest)
    print("[d3-cosine] computing desktop FP32 embeddings...")
    fp32_emb = desktop_fp32_embeddings(x, device=args.device)
    print("[d3-cosine] computing desktop ESP-PPQ INT8-sim embeddings "
          "(quantizing a COPY of the winner ONNX)...")
    int8sim_emb, espdl_out = desktop_int8_sim_embeddings(x, device=args.device)

    np.save(os.path.join(WORK, "fp32_emb.npy"), fp32_emb)
    np.save(os.path.join(WORK, "int8sim_emb.npy"), int8sim_emb)

    if not args.capture:
        rec = {
            "task": "D3 on-chip cosine confirmation",
            "status": "pending_hardware",
            "note": ("Desktop references computed and cached "
                     f"({WORK}/fp32_emb.npy, int8sim_emb.npy). No board "
                     "capture provided yet -- CLAUDE.md §4: on-chip "
                     "numbers are never simulated. Human step: flash "
                     "firmware/ (D3 mode staged) and paste the serial "
                     "capture, then re-run with --capture <log>."),
            "n_images": n,
            "espdl_sha256": manifest["espdl_sha256"],
            "desktop_espdl_used_for_sim": os.path.relpath(espdl_out, ROOT),
            "pending_human": ("flash firmware/ (D3 mode: models/d3/"
                              "recognizer.espdl + d3_images.bin already "
                              "staged), capture serial BENCH_D3_EMB lines, "
                              "paste into a file, re-run this script with "
                              "--capture <file>"),
        }
        os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
        with open(OUT_JSON, "w") as f:
            json.dump(rec, f, indent=2)
        print(f"[d3-cosine] desktop-only pass done -> {OUT_JSON} "
              "(status=pending_hardware)")
        return

    print(f"[d3-cosine] parsing capture {args.capture} ...")
    chip_embs = parse_capture(args.capture)
    print(f"[d3-cosine] parsed {len(chip_embs)}/{n} BENCH_D3_EMB rows")
    if len(chip_embs) == 0:
        print("ERROR: no BENCH_D3_EMB lines found in the capture. Check "
              "that the D3-mode firmware was actually flashed (not the "
              "default A4 bench) and that the paste is complete.",
              file=sys.stderr)
        sys.exit(1)

    per_image = []
    cos_int8 = []
    cos_fp32 = []
    for i in range(n):
        if i not in chip_embs:
            per_image.append({"idx": i, "image": manifest["images"][i],
                              "missing": True})
            continue
        chip = chip_embs[i]
        if chip.shape[0] != fp32_emb.shape[1]:
            per_image.append({"idx": i, "image": manifest["images"][i],
                              "error": f"dim mismatch chip={chip.shape[0]} "
                              f"expected={fp32_emb.shape[1]}"})
            continue
        c_int8 = cosine(chip, int8sim_emb[i])
        c_fp32 = cosine(chip, fp32_emb[i])
        cos_int8.append(c_int8)
        cos_fp32.append(c_fp32)
        entry = {"idx": i, "image": manifest["images"][i],
                 "cosine_vs_int8sim": c_int8, "cosine_vs_fp32": c_fp32}
        if c_int8 < COSINE_FLAG_THRESHOLD:
            entry["flag"] = (f"cosine_vs_int8sim {c_int8:.4f} < "
                             f"{COSINE_FLAG_THRESHOLD} -- usual suspects: "
                             "LUT-activation rounding (h-swish/PReLU table "
                             "quantization) or a Resize op's INT8 path "
                             "diverging between the on-chip kernel and the "
                             "TorchExecutor simulation; compare against "
                             "c2_quant/realint8_battery/*.espdl.json op "
                             "census for this model.")
        per_image.append(entry)

    missing = [p["idx"] for p in per_image if p.get("missing")]
    rec = {
        "task": "D3 on-chip cosine confirmation",
        "status": "complete" if not missing else "partial_capture",
        "n_images": n,
        "n_captured": len(chip_embs),
        "n_missing": len(missing),
        "missing_indices": missing,
        "espdl_sha256": manifest["espdl_sha256"],
        "desktop_espdl_used_for_sim": os.path.relpath(espdl_out, ROOT),
        "cosine_vs_int8sim": {
            "mean": float(np.mean(cos_int8)) if cos_int8 else None,
            "min": float(np.min(cos_int8)) if cos_int8 else None,
            "n_below_0.995": int(sum(1 for c in cos_int8 if c < COSINE_FLAG_THRESHOLD)),
        },
        "cosine_vs_fp32": {
            "mean": float(np.mean(cos_fp32)) if cos_fp32 else None,
            "min": float(np.min(cos_fp32)) if cos_fp32 else None,
        },
        "target": f"cosine_vs_int8sim >= {COSINE_FLAG_THRESHOLD} (or "
                  "documented diagnosis per flagged image)",
        "gate_pass": (min(cos_int8) >= COSINE_FLAG_THRESHOLD) if cos_int8 else None,
        "per_image": per_image,
        "capture_source": os.path.relpath(os.path.abspath(args.capture), ROOT),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(rec, f, indent=2)

    if cos_int8:
        print(f"[d3-cosine] cosine vs INT8-sim: mean={np.mean(cos_int8):.5f} "
              f"min={np.min(cos_int8):.5f}")
        print(f"[d3-cosine] cosine vs FP32:     mean={np.mean(cos_fp32):.5f} "
              f"min={np.min(cos_fp32):.5f}")
    print(f"[d3-cosine] wrote {OUT_JSON} (status={rec['status']})")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(cos_int8, bins=30, alpha=0.7, label="vs desktop INT8-sim")
        ax.hist(cos_fp32, bins=30, alpha=0.5, label="vs desktop FP32")
        ax.axvline(COSINE_FLAG_THRESHOLD, color="red", linestyle="--",
                  label=f"flag threshold {COSINE_FLAG_THRESHOLD}")
        ax.set_xlabel("cosine similarity (on-chip vs desktop)")
        ax.set_ylabel("count (of 100 fixed images)")
        ax.set_title("D3: on-chip vs desktop embedding cosine")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_FIG, dpi=150)
        print(f"[d3-cosine] wrote {OUT_FIG}")
    except Exception as e:
        print(f"[d3-cosine] figure skipped: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
