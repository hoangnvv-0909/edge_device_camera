#!/usr/bin/env python3
"""FP32 face verification pipeline for desktop evaluation.

The pipeline joins the models selected by the project:

    RetinaFace-MobileNet0.25 @ 224
        -> five-point ArcFace alignment @ 112
        -> MobileFaceNet trained on WebFace4M
        -> cosine similarity

Input images are read by OpenCV in BGR.  The aligned crop is converted to RGB
before it is passed to the recognizer, matching recognition/models.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from detection.detectors import make_runner
from recognition.models import Embedder


# InsightFace/ArcFace five-point template for a 112 x 112 crop.  Point order:
# left eye, right eye, nose, left mouth corner, right mouth corner.
ARCFACE_TEMPLATE_112 = np.array(
    [[38.2946, 51.6963],
     [73.5318, 51.5014],
     [56.0252, 71.7366],
     [41.5493, 92.3655],
     [70.7299, 92.2041]],
    dtype=np.float32,
)

# This threshold came from already-aligned CelebA-derived use-case images.  It
# is useful for a smoke test, but must be calibrated again on end-to-end camera
# images before deployment.
REFERENCE_COSINE_THRESHOLD = 0.3529


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform mapping ``src`` points to ``dst``.

    Returns a 2 x 3 matrix accepted by cv2.warpAffine.  This is the Umeyama
    solution with reflection disabled.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError(f"expected matching N x 2 points, got {src.shape} and {dst.shape}")
    if len(src) < 2 or not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("landmarks must contain at least two finite points")

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean
    src_variance = np.sum(src_centered * src_centered) / len(src)
    if src_variance <= np.finfo(np.float64).eps:
        raise ValueError("degenerate source landmarks")

    covariance = dst_centered.T @ src_centered / len(src)
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1.0
    rotation = u @ np.diag(sign) @ vt
    scale = float(np.dot(singular, sign) / src_variance)
    translation = dst_mean - scale * rotation @ src_mean
    return np.column_stack((scale * rotation, translation)).astype(np.float32)


def align_face_bgr(img_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Align a BGR face using five landmarks and return RGB uint8 112 x 112."""
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("img_bgr must be an H x W x 3 image")
    landmarks = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    matrix = similarity_transform(landmarks, ARCFACE_TEMPLATE_112)
    aligned_bgr = cv2.warpAffine(
        img_bgr,
        matrix,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)


def select_primary_face(detections: np.ndarray) -> np.ndarray | None:
    """Choose the highest-confidence face, matching the evaluation protocol."""
    detections = np.asarray(detections)
    if detections.size == 0:
        return None
    if detections.ndim != 2 or detections.shape[1] != 15:
        raise ValueError(f"expected N x 15 detections, got {detections.shape}")
    return detections[int(np.argmax(detections[:, 4]))]


class FacePipeline:
    """Detector -> alignment -> recognizer pipeline running FP32 on CPU."""

    def __init__(self, detector: str = "retinaface", detector_size: int = 224,
                 recognizer: str = "mobilefacenet_webface4m"):
        self.detector_name = detector
        self.detector_size = detector_size
        self.recognizer_name = recognizer
        self.detector = make_runner(detector, detector_size)
        self.recognizer = Embedder(recognizer)

    def process(self, img_bgr: np.ndarray) -> dict:
        detections = self.detector.detect(img_bgr, mode="usecase")
        primary = select_primary_face(detections)
        result = {
            "face_count": int(len(detections)),
            "detections": detections.astype(float).tolist(),
            "selected_detection": None,
            "aligned_rgb": None,
            "embedding": None,
        }
        if primary is None:
            return result

        landmarks = primary[5:15].reshape(5, 2)
        aligned_rgb = align_face_bgr(img_bgr, landmarks)
        embedding = self.recognizer.embed_batch([aligned_rgb])[0]
        result.update({
            "selected_detection": primary.astype(float).tolist(),
            "aligned_rgb": aligned_rgb,
            "embedding": embedding,
        })
        return result

    def process_path(self, path: os.PathLike | str) -> dict:
        path = Path(path)
        img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        result = self.process(img_bgr)
        result["path"] = str(path.resolve())
        result["image_bgr"] = img_bgr
        return result


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"embedding shapes differ: {a.shape} vs {b.shape}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        raise ValueError("zero-length embedding")
    return float(np.dot(a, b) / denom)


def draw_detections(img_bgr: np.ndarray, detections: list, selected: list | None) -> np.ndarray:
    out = img_bgr.copy()
    selected_array = None if selected is None else np.asarray(selected, dtype=np.float32)
    colors = [(255, 0, 0), (255, 255, 0), (0, 255, 255), (255, 0, 255), (0, 165, 255)]
    for raw in detections:
        det = np.asarray(raw, dtype=np.float32)
        is_selected = selected_array is not None and np.allclose(det, selected_array)
        color = (0, 255, 0) if is_selected else (128, 128, 128)
        x1, y1, x2, y2 = np.rint(det[:4]).astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2 if is_selected else 1)
        cv2.putText(out, f"{det[4]:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        if is_selected:
            for point, point_color in zip(det[5:15].reshape(5, 2), colors):
                cv2.circle(out, tuple(np.rint(point).astype(int)), 2, point_color, -1)
    return out


def _public_result(result: dict) -> dict:
    """Remove image arrays and retain compact, JSON-serializable metadata."""
    selected = result["selected_detection"]
    out = {
        "path": result["path"],
        "face_count": result["face_count"],
        "selected_detection": selected,
    }
    if selected is not None:
        embedding = result["embedding"]
        out["embedding_dim"] = int(len(embedding))
        out["embedding_norm"] = round(float(np.linalg.norm(embedding)), 6)
    return out


def _save_result(result: dict, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated = draw_detections(result["image_bgr"], result["detections"],
                                result["selected_detection"])
    if not cv2.imwrite(str(out_dir / f"{stem}_detected.jpg"), annotated):
        raise OSError(f"failed to write {out_dir / f'{stem}_detected.jpg'}")
    if result["aligned_rgb"] is not None:
        aligned_bgr = cv2.cvtColor(result["aligned_rgb"], cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(out_dir / f"{stem}_aligned.jpg"), aligned_bgr):
            raise OSError(f"failed to write {out_dir / f'{stem}_aligned.jpg'}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RetinaFace/YuNet -> ArcFace alignment -> MobileFaceNet verification")
    parser.add_argument("image", help="probe image")
    parser.add_argument("--reference", help="optional reference image to compare against")
    parser.add_argument("--detector", choices=("retinaface", "yunet_n"), default="retinaface")
    parser.add_argument("--detector-size", choices=(160, 224, 320), type=int, default=224)
    parser.add_argument("--recognizer", default="mobilefacenet_webface4m")
    parser.add_argument("--threshold", type=float, default=REFERENCE_COSINE_THRESHOLD,
                        help="cosine match threshold; default is only a benchmark reference")
    parser.add_argument("--out", default="pipeline_eval/smoke",
                        help="directory for detected/aligned images and result.json")
    args = parser.parse_args()

    pipeline = FacePipeline(args.detector, args.detector_size, args.recognizer)
    probe = pipeline.process_path(args.image)
    reference = pipeline.process_path(args.reference) if args.reference else None

    report = {
        "precision": "FP32 ONNX on CPU",
        "detector": args.detector,
        "detector_size": args.detector_size,
        "recognizer": args.recognizer,
        "probe": _public_result(probe),
    }
    if reference is not None:
        report["reference"] = _public_result(reference)

    out_dir = Path(args.out)
    _save_result(probe, out_dir, "probe")
    if reference is not None:
        _save_result(reference, out_dir, "reference")

    missing = []
    if probe["embedding"] is None:
        missing.append("probe")
    if reference is not None and reference["embedding"] is None:
        missing.append("reference")
    if missing:
        report["error"] = f"no face detected in: {', '.join(missing)}"
    elif reference is not None:
        cosine = cosine_similarity(reference["embedding"], probe["embedding"])
        report["verification"] = {
            "cosine_similarity": round(cosine, 6),
            "threshold": args.threshold,
            "is_match": bool(cosine >= args.threshold),
            "threshold_note": "reference from aligned use-case data; recalibrate end-to-end",
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "result.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
