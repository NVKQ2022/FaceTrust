"""
Latency Profiling and Biometric Accuracy Evaluation utilities (FAR/FRR, APCER/BPCER).
"""

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from PIL import Image

from facetrust.core.client import FaceTrust
from facetrust.utils.image import ImageCodec


def benchmark_latency(
    auth: FaceTrust,
    image: Union[str, bytes, np.ndarray, Image.Image],
    iterations: int = 10,
    warmup: int = 1,
    check_liveness: bool = True,
    color_format: str = "bgr",
) -> Dict[str, Any]:
    """
    Profiles per-stage execution latency (decode, detect, liveness, align, embed)
    and steady-state throughput (FPS).
    """
    if iterations < 1:
        raise ValueError("iterations must be >= 1.")

    def _run_once() -> Optional[Dict[str, float]]:
        t0 = time.perf_counter()
        img_bgr = ImageCodec.to_bgr(image, color_format=color_format)
        t1 = time.perf_counter()

        face = auth.detector.detect_best(
            img_bgr, strategy=auth.config.face_selection_strategy
        )
        t2 = time.perf_counter()
        if not face:
            return None

        if check_liveness and auth.antispoofer:
            auth.antispoofer.check_liveness(img_bgr, face.bbox)
        t3 = time.perf_counter()

        crop = auth.aligner.align_and_crop(img_bgr, face)
        tensor = auth.aligner.normalize_tensor(crop)
        t4 = time.perf_counter()

        auth.embedder.extract(tensor, normalize=True)
        t5 = time.perf_counter()

        return {
            "decode_ms": (t1 - t0) * 1000.0,
            "detect_ms": (t2 - t1) * 1000.0,
            "liveness_ms": (t3 - t2) * 1000.0,
            "align_ms": (t4 - t3) * 1000.0,
            "embed_ms": (t5 - t4) * 1000.0,
            "total_ms": (t5 - t0) * 1000.0,
        }

    for _ in range(max(0, warmup)):
        _run_once()

    records: List[Dict[str, float]] = []
    for _ in range(iterations):
        sample = _run_once()
        if sample is not None:
            records.append(sample)

    if not records:
        raise RuntimeError("No face detected during benchmark image evaluation.")

    summary: Dict[str, Any] = {
        "iterations": len(records),
        "device": auth.config.device,
    }
    for key in ("decode_ms", "detect_ms", "liveness_ms", "align_ms", "embed_ms", "total_ms"):
        vals = [r[key] for r in records]
        summary[f"mean_{key}"] = round(float(np.mean(vals)), 3)

    totals = [r["total_ms"] for r in records]
    summary["p95_total_ms"] = round(float(np.percentile(totals, 95)), 3)
    mean_total = summary["mean_total_ms"]
    summary["fps"] = round(1000.0 / mean_total, 2) if mean_total > 0 else 0.0
    return summary


def evaluate_pairs(
    auth: FaceTrust,
    genuine_pairs: Sequence[Tuple[Any, Any]],
    imposter_pairs: Sequence[Tuple[Any, Any]],
    threshold: Optional[float] = None,
    check_liveness: bool = False,
) -> Dict[str, Any]:
    """
    Computes verification FAR (False Acceptance Rate), FRR (False Rejection Rate),
    and accuracy on labeled genuine/imposter image pairs.
    """
    thresh = threshold if threshold is not None else auth.config.similarity_threshold
    gen_sims = [
        auth.verify(a, b, threshold=thresh, check_liveness=check_liveness)
        for a, b in genuine_pairs
    ]
    imp_sims = [
        auth.verify(a, b, threshold=thresh, check_liveness=check_liveness)
        for a, b in imposter_pairs
    ]

    false_rejects = sum(1 for r in gen_sims if not r.is_match)
    false_accepts = sum(1 for r in imp_sims if r.is_match)

    n_gen = len(gen_sims)
    n_imp = len(imp_sims)
    total = n_gen + n_imp

    frr = false_rejects / n_gen if n_gen else 0.0
    far = false_accepts / n_imp if n_imp else 0.0
    acc = (total - false_rejects - false_accepts) / total if total else 0.0

    return {
        "threshold": thresh,
        "genuine_pairs": n_gen,
        "imposter_pairs": n_imp,
        "far": round(far, 4),
        "frr": round(frr, 4),
        "accuracy": round(acc, 4),
        "mean_genuine_similarity": round(
            float(np.mean([r.similarity for r in gen_sims])), 4
        )
        if n_gen
        else 0.0,
        "mean_imposter_similarity": round(
            float(np.mean([r.similarity for r in imp_sims])), 4
        )
        if n_imp
        else 0.0,
    }


def evaluate_liveness(
    auth: FaceTrust,
    live_images: Sequence[Any],
    spoof_images: Sequence[Any],
) -> Dict[str, Any]:
    """
    Computes ISO-aligned PAD metrics:
    - APCER: Attack Presentation Classification Error Rate (spoofs misclassified as real)
    - BPCER: Bona Fide Presentation Classification Error Rate (real faces rejected)
    """
    live_res = [auth.check_liveness(img) for img in live_images]
    spoof_res = [auth.check_liveness(img) for img in spoof_images]

    bpcer = sum(1 for r in live_res if not r.is_real) / len(live_res) if live_res else 0.0
    apcer = sum(1 for r in spoof_res if r.is_real) / len(spoof_res) if spoof_res else 0.0

    return {
        "live_samples": len(live_res),
        "spoof_samples": len(spoof_res),
        "apcer": round(apcer, 4),
        "bpcer": round(bpcer, 4),
        "acer": round((apcer + bpcer) / 2.0, 4),
    }
