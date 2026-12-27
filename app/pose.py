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
    """Fast heuristic check before heavy diffusion runs (resolution check only)."""
    w, h = image.size
    warning: str | None = None
    if min(w, h) < 384:
        warning = "Low resolution photo (<384px) — higher resolution recommended."
    return PoseAnalysis(pose_label="Detected", quality_warning=warning)


def is_garment_worn_by_model(image: Image.Image) -> bool:
    """Detect whether a garment photo contains a human model (face/head) vs. a pure flat-lay."""
    import cv2

    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]

    # 1. Fast Haar cascade frontal face check (catches studio model photos reliably).
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if cascade_path.exists():
        clf = cv2.CascadeClassifier(str(cascade_path))
        faces = clf.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(max(24, w // 12), max(24, h // 12)),
        )
        if len(faces) > 0:
            return True

    # 2. Fallback: check upper-region skin-tone presence for headless/profile model shots.
    hsv = cv2.cvtColor(rgb[: int(h * 0.45), :], cv2.COLOR_RGB2HSV)
    skin_mask = cv2.inRange(
        hsv,
        np.array([0, 35, 50], dtype=np.uint8),
        np.array([25, 190, 255], dtype=np.uint8),
    )
    skin_ratio = float(np.count_nonzero(skin_mask)) / max(1, skin_mask.size)
    return skin_ratio > 0.14


def is_grayscale_image(image: Image.Image, threshold: float = 4.0) -> bool:
    """Return True if an RGB image is effectively black-and-white / monochrome."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    diff_rg = float(np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1])))
    diff_gb = float(np.mean(np.abs(arr[:, :, 1] - arr[:, :, 2])))
    return max(diff_rg, diff_gb) < threshold


def pad_to_canvas(
    image: Image.Image,
    canvas_size: tuple[int, int] = (576, 864),
    fill_color: tuple[int, int, int] | None = None,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Letterbox an image into canvas_size preserving 100% of its pixels and aspect ratio.

    Uses edge-replicated background fill when fill_color is None to eliminate harsh white
    bar seams in diffusion outputs.
    """
    import cv2

    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    cw, ch = canvas_size
    scale = min(cw / max(1, orig_w), ch / max(1, orig_h))
    fit_w = max(1, int(round(orig_w * scale)))
    fit_h = max(1, int(round(orig_h * scale)))

    resized = rgb.resize((fit_w, fit_h), resample=Image.Resampling.LANCZOS)
    left = (cw - fit_w) // 2
    top = (ch - fit_h) // 2
    right_pad = cw - fit_w - left
    bottom_pad = ch - fit_h - top

    if fill_color is not None:
        canvas = Image.new("RGB", (cw, ch), fill_color)
        canvas.paste(resized, (left, top))
    else:
        arr = np.array(resized)
        padded = cv2.copyMakeBorder(
            arr, top, bottom_pad, left, right_pad, borderType=cv2.BORDER_REPLICATE
        )
        canvas = Image.fromarray(padded)
    return canvas, (left, top, left + fit_w, top + fit_h)


def restore_original_size(
    generated: Image.Image,
    crop_box: tuple[int, int, int, int],
    canvas_size: tuple[int, int],
    original_size: tuple[int, int],
    sharpen: bool = True,
) -> Image.Image:
    """Unpad generated canvas and resize strictly back to the user's exact (width, height)."""
    from PIL import ImageFilter

    gen_w, gen_h = generated.size
    cw, ch = canvas_size
    sx = gen_w / max(1, cw)
    sy = gen_h / max(1, ch)

    left = max(0, int(round(crop_box[0] * sx)))
    top = max(0, int(round(crop_box[1] * sy)))
    right = min(gen_w, max(left + 1, int(round(crop_box[2] * sx))))
    bottom = min(gen_h, max(top + 1, int(round(crop_box[3] * sy))))

    unpadded = generated.convert("RGB").crop((left, top, right, bottom))
    restored = unpadded.resize(original_size, resample=Image.Resampling.LANCZOS)
    if sharpen:
        restored = restored.filter(ImageFilter.UnsharpMask(radius=0.9, percent=35, threshold=4))
    return restored


def remap_keypoints_to_original(
    keypoints: list[list[float]],
    crop_box: tuple[int, int, int, int],
    original_size: tuple[int, int],
) -> list[list[float]]:
    """Map keypoints from the padded canvas coordinate space back to exact original pixels."""
    if not keypoints:
        return []
    left, top, right, bottom = crop_box
    fit_w = max(1.0, float(right - left))
    fit_h = max(1.0, float(bottom - top))
    orig_w, orig_h = original_size
    sx = orig_w / fit_w
    sy = orig_h / fit_h

    remapped: list[list[float]] = []
    for pt in keypoints:
        x = (pt[0] - left) * sx
        y = (pt[1] - top) * sy
        score = pt[2] if len(pt) > 2 else 1.0
        rx = round(max(0.0, min(float(orig_w), x)), 1)
        ry = round(max(0.0, min(float(orig_h), y)), 1)
        remapped.append([rx, ry, score])
    return remapped


# FashnHumanParser semantic label IDs for 100% pixel-locked background preservation.
_EDITABLE_LABELS: dict[str, set[int]] = {
    "tops": {3, 12, 16},  # top, arms (for sleeve length change), torso
    "bottoms": {5, 6, 7, 14},  # skirt, pants, belt, legs
    "one-pieces": {3, 4, 5, 6, 7, 12, 14, 16},
}
_STRICT_PROTECTED_LABELS: set[int] = {
    1, 2, 8, 9, 11, 13, 17,  # face, hair, bag, hat, glasses, hands, watch/jewelry
}


def lock_background_pixels(
    original_rgb: Image.Image,
    generated_rgb: Image.Image,
    parser,
    category: str = "tops",
    feather_px: int = 5,
) -> Image.Image:
    """Keep background, face, hair, hands, watch, and untouched clothing 100% original pixels."""
    import cv2

    orig = np.array(original_rgb.convert("RGB"))
    gen = np.array(generated_rgb.convert("RGB"))
    if gen.shape[:2] != orig.shape[:2]:
        gen = cv2.resize(gen, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_LANCZOS4)

    seg_orig = parser.predict(original_rgb.convert("RGB"))
    if seg_orig.shape != orig.shape[:2]:
        seg_orig = cv2.resize(
            seg_orig.astype(np.uint8),
            (orig.shape[1], orig.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    editable_ids = _EDITABLE_LABELS.get(category, {3, 12, 16})
    editable = np.isin(seg_orig, list(editable_ids)).astype(np.uint8)

    # Dilate slightly so collars, hems, and loose sleeves blend cleanly without seams.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    editable = cv2.dilate(editable, kernel, iterations=1)

    # Strictly protect face, hair, glasses, hands, watch/jewelry, hat, and bags from ANY change.
    protected = np.isin(seg_orig, list(_STRICT_PROTECTED_LABELS)).astype(np.uint8)
    editable[protected == 1] = 0

    alpha = editable.astype(np.float32)
    ksize = feather_px * 2 + 1
    alpha = cv2.GaussianBlur(alpha, (ksize, ksize), 0)
    # Re-zero strict background far outside the garment so 100% of wall/couch stays exact.
    far_bg = cv2.erode(
        (seg_orig == 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=1,
    )
    alpha[far_bg == 1] = 0.0
    alpha3 = alpha[:, :, None]

    blended = gen.astype(np.float32) * alpha3 + orig.astype(np.float32) * (1.0 - alpha3)
    return Image.fromarray(np.clip(np.round(blended), 0, 255).astype(np.uint8))
