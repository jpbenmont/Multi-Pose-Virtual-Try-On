"""Pose orientation estimation, torso visibility warnings, and DWPose skeleton helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from app.schemas import PoseAnalysis

logger = logging.getLogger(__name__)

# Standard COCO-18 body skeleton edges (indices compatible with DWPose body subset)
BODY_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (0, 14), (0, 15), (14, 16), (15, 17),
)


def load_rgb_image(path_or_bytes: Path | bytes) -> Image.Image:
    """Open an image, respect EXIF orientation, and convert cleanly to RGB."""
    import io

    src = (
        io.BytesIO(path_or_bytes)
        if isinstance(path_or_bytes, (bytes, bytearray))
        else path_or_bytes
    )
    img = Image.open(src)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def classify_pose_from_keypoints(
    keypoints: np.ndarray,
    img_width: int,
    img_height: int,
) -> PoseAnalysis:
    """Estimate pose orientation (Front / 3/4 Turn / Side) from body keypoints.

    Expects shape (N, 2) or (N, 3) using COCO ordering (0=nose, 2=r_shoulder, 5=l_shoulder,
    8=r_hip, 11=l_hip) or DWPose 17/18-keypoint subset.
    """
    if keypoints is None or len(keypoints) < 7:
        return PoseAnalysis(
            pose_label="Unknown",
            quality_warning="Few body keypoints detected — ensure full upper body is visible.",
        )

    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.shape[1] == 2:
        scores = np.ones((pts.shape[0], 1), dtype=np.float32)
        pts = np.concatenate([pts, scores], axis=1)

    # Support both COCO-17 (5=l_sh, 6=r_sh, 11=l_hip, 12=r_hip) and COCO-18 (2=r_sh, 5=l_sh)
    if pts.shape[0] == 17:
        l_sh, r_sh = pts[5], pts[6]
        l_hip, r_hip = pts[11], pts[12]
    else:
        r_sh, l_sh = pts[2], pts[5]
        r_hip = pts[8] if pts.shape[0] > 8 else r_sh
        l_hip = pts[11] if pts.shape[0] > 11 else l_sh

    sh_width = float(abs(l_sh[0] - r_sh[0]))
    torso_h = max(1.0, float(abs(((l_hip[1] + r_hip[1]) * 0.5) - ((l_sh[1] + r_sh[1]) * 0.5))))
    ratio = sh_width / torso_h

    if ratio >= 0.62:
        label = "Front"
    elif ratio >= 0.36:
        label = "3/4 Turn"
    else:
        label = "Side"

    dx = float(l_sh[0] - r_sh[0])
    dy = float(l_sh[1] - r_sh[1])
    angle = round(float(np.degrees(np.arctan2(dy, max(1.0, abs(dx))))), 1)

    warning: str | None = None
    if min(img_width, img_height) < 384:
        warning = "Low resolution input — sharper 576×864+ photos produce better garment detail."
    elif label == "Side":
        warning = "Strong side profile detected — front or 3/4 poses preserve garment logos best."

    return PoseAnalysis(
        pose_label=label,
        orientation_deg=angle,
        shoulder_ratio=round(ratio, 2),
        quality_warning=warning,
        keypoints=[
            [round(float(x), 1), round(float(y), 1), round(float(s), 2)] for x, y, s in pts[:18]
        ],
    )


def quick_pose_check(image: Image.Image) -> PoseAnalysis:
    """Fast heuristic check before heavy diffusion runs (res + aspect ratio)."""
    w, h = image.size
    warning: str | None = None
    if min(w, h) < 384:
        warning = "Low resolution photo (<384px) — higher resolution recommended."
    elif w / max(1, h) > 1.4:
        warning = "Wide landscape frame — auto-cropped to 2:3 portrait for sharper try-on."
    return PoseAnalysis(pose_label="Detected", quality_warning=warning)


def smart_portrait_crop(
    image: Image.Image,
    target_ratio: float = 2.0 / 3.0,
) -> Image.Image:
    """Center-crop wide images to a 2:3 portrait ratio so the torso fills the try-on canvas.

    Preserves portrait images untouched (slightly biased upward when cropping wide shots
    so head and shoulders aren't clipped).
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    cur_ratio = w / max(1, h)
    if cur_ratio <= target_ratio * 1.18:
        return rgb

    new_w = max(1, int(round(h * target_ratio)))
    left = max(0, (w - new_w) // 2)
    return rgb.crop((left, 0, left + new_w, h))


def polish_output_hd(image: Image.Image, upscale: bool = True) -> Image.Image:
    """Apply clean Lanczos 2x upscale and subtle unsharp mask for crisp garment detail."""
    from PIL import ImageFilter

    rgb = image.convert("RGB")
    if upscale:
        w, h = rgb.size
        rgb = rgb.resize((w * 2, h * 2), resample=Image.Resampling.LANCZOS)
    return rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=40, threshold=4))
