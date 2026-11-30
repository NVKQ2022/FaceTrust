"""
Multi-Frame Video / Temporal Liveness Evaluation Pipeline.
Combines frame-level passive anti-spoofing confidence with landmark motion analysis.
"""

from typing import List, Optional, Sequence, Union
import numpy as np
from PIL import Image

from facetrust.backends.base import BaseAntiSpoofer, BaseDetector
from facetrust.core.types import FaceDetection, VideoLivenessResult
from facetrust.utils.image import ImageCodec


def _landmark_vector(face: FaceDetection) -> np.ndarray:
    kp = face.keypoints
    return np.array(
        [
            [kp.right_eye.x, kp.right_eye.y],
            [kp.left_eye.x, kp.left_eye.y],
            [kp.nose_tip.x, kp.nose_tip.y],
            [kp.mouth_center.x, kp.mouth_center.y],
        ],
        dtype=np.float32,
    )


def evaluate_video_liveness(
    frames: Sequence[Union[str, bytes, np.ndarray, Image.Image]],
    detector: BaseDetector,
    antispoofer: BaseAntiSpoofer,
    liveness_threshold: float = 0.60,
    selection_strategy: str = "prominent",
    min_real_ratio: float = 0.70,
    min_motion_score: float = 0.005,
    color_format: str = "bgr",
) -> VideoLivenessResult:
    """
    Evaluates temporal liveness over a sequence of frames by verifying passive
    anti-spoofing consistency alongside normalized inter-frame landmark motion.
    """
    confidences: List[float] = []
    real_count = 0
    print_votes = 0
    replay_votes = 0
    motion_deltas: List[float] = []
    prev_pts: Optional[np.ndarray] = None

    for frame in frames:
        img_bgr = ImageCodec.to_bgr(frame, color_format=color_format)
        face = detector.detect_best(img_bgr, strategy=selection_strategy)
        if not face:
            continue

        live = antispoofer.check_liveness(img_bgr, face.bbox)
        confidences.append(live.confidence)
        if live.is_real:
            real_count += 1
        elif live.attack_type == "print":
            print_votes += 1
        else:
            replay_votes += 1

        pts = _landmark_vector(face)
        if prev_pts is not None:
            drift = float(np.linalg.norm(pts - prev_pts, axis=1).mean())
            motion_deltas.append(drift / max(float(face.bbox.width), 1.0))
        prev_pts = pts

    evaluated = len(confidences)
    if evaluated == 0:
        return VideoLivenessResult(
            is_real=False,
            confidence=0.0,
            frames_evaluated=0,
            real_frame_ratio=0.0,
            motion_score=0.0,
            label="No Face",
            attack_type=None,
        )

    mean_conf = float(np.mean(confidences))
    real_ratio = real_count / evaluated
    motion_score = float(np.mean(motion_deltas)) if motion_deltas else 0.0

    passive_ok = real_ratio >= min_real_ratio and mean_conf >= liveness_threshold
    motion_ok = min_motion_score <= 0.0 or evaluated < 2 or motion_score >= min_motion_score

    if not passive_ok:
        attack = "print" if print_votes >= replay_votes else "replay"
        return VideoLivenessResult(
            is_real=False,
            confidence=round(mean_conf, 4),
            frames_evaluated=evaluated,
            real_frame_ratio=round(real_ratio, 4),
            motion_score=round(motion_score, 4),
            label="Spoof",
            attack_type=attack,
        )

    if not motion_ok:
        return VideoLivenessResult(
            is_real=False,
            confidence=round(mean_conf, 4),
            frames_evaluated=evaluated,
            real_frame_ratio=round(real_ratio, 4),
            motion_score=round(motion_score, 4),
            label="Spoof",
            attack_type="static_replay",
        )

    return VideoLivenessResult(
        is_real=True,
        confidence=round(mean_conf, 4),
        frames_evaluated=evaluated,
        real_frame_ratio=round(real_ratio, 4),
        motion_score=round(motion_score, 4),
        label="Real",
        attack_type=None,
    )
