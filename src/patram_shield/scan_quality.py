"""Layer 0: Fast CPU pre-flight scan quality telemetry and perturbation enhancement."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy.ndimage import convolve, rotate

from patram_shield.schemas import ScanQualityReport

_LAPLACIAN_KERNEL = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def _estimate_skew_degrees(gray_small: np.ndarray) -> float:
    """Estimate document skew in [-12, +12] degrees by maximizing row-projection variance."""
    # Invert so text pixels are high intensity
    inv = 255.0 - gray_small
    thresh = np.percentile(inv, 85)
    binary = (inv > max(thresh, 25.0)).astype(np.float32)
    if binary.mean() < 0.002:
        return 0.0

    best_angle = 0.0
    best_var = -1.0
    for angle in range(-12, 13, 2):
        rot = rotate(binary, angle=angle, reshape=False, order=1, mode="constant", cval=0.0)
        row_sums = rot.sum(axis=1)
        score = float(np.var(row_sums))
        if score > best_var:
            best_var = score
            best_angle = float(angle)

    # Fine search around best coarse angle
    for angle in np.linspace(best_angle - 1.5, best_angle + 1.5, 7):
        rot = rotate(binary, angle=float(angle), reshape=False, order=1, mode="constant", cval=0.0)
        score = float(np.var(rot.sum(axis=1)))
        if score > best_var:
            best_var = score
            best_angle = float(angle)

    return round(best_angle, 2)


def assess_scan_quality(
    image: Image.Image,
    blur_hard_cutoff: float = 18.0,
    blur_soft_cutoff: float = 55.0,
    min_ink_density: float = 0.004,
    max_ink_density: float = 0.85,
) -> ScanQualityReport:
    """Compute deterministic pre-flight scan quality metrics in <25ms on CPU."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    gray_img = rgb.convert("L")
    gray = np.asarray(gray_img, dtype=np.float32)

    # 1. Sharpness via 2D Laplacian variance (normalized on capped analysis size for DPI consistency)
    max_side = max(width, height)
    if max_side > 1200:
        scale = 1200.0 / max_side
        resized_gray = np.asarray(
            gray_img.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    else:
        resized_gray = gray

    lap = convolve(resized_gray, _LAPLACIAN_KERNEL, mode="reflect")
    blur_score = float(np.var(lap))

    # 2. Contrast & clipping
    p5, p95 = np.percentile(resized_gray, [5, 95])
    contrast_score = float(np.clip((p95 - p5) / 255.0, 0.0, 1.0))
    clipping_fraction = float(np.mean((resized_gray <= 5.0) | (resized_gray >= 250.0)))

    # 3. Foreground ink density (adaptive threshold relative to page background median)
    bg_median = float(np.median(resized_gray))
    ink_mask = resized_gray < max(25.0, bg_median - 35.0)
    ink_density = float(np.mean(ink_mask))

    # 4. Coarse skew estimate on downsampled copy
    skew_w = min(360, width)
    skew_h = max(1, int(height * (skew_w / max(width, 1))))
    small_gray = np.asarray(gray_img.resize((skew_w, skew_h), Image.Resampling.BILINEAR), dtype=np.float32)
    skew_deg = _estimate_skew_degrees(small_gray)

    issues: list[str] = []
    is_unreadable = False

    if min(width, height) < 250:
        issues.append(f"Very low resolution ({width}x{height}px); text may be illegible.")
        is_unreadable = True
    elif min(width, height) < 480:
        issues.append(f"Low resolution ({width}x{height}px); small digits at risk.")

    if ink_density < min_ink_density:
        issues.append(f"Page appears blank or washed out (ink density {ink_density:.4f} < {min_ink_density}).")
        is_unreadable = True
    elif ink_density > max_ink_density:
        issues.append(f"Page appears blacked out / inverted (ink density {ink_density:.2f}).")
        is_unreadable = True

    if blur_score < blur_hard_cutoff:
        issues.append(f"Severe blur detected (Laplacian var {blur_score:.1f} < {blur_hard_cutoff}); re-scan required.")
        is_unreadable = True
    elif blur_score < blur_soft_cutoff:
        issues.append(f"Moderate blur detected (Laplacian var {blur_score:.1f}); high silent-error risk.")

    if contrast_score < 0.12:
        issues.append(f"Very low contrast ({contrast_score:.2f}); faded or shadowed scan.")
        if contrast_score < 0.06:
            is_unreadable = True

    if abs(skew_deg) >= 6.0:
        issues.append(f"Significant page skew (~{skew_deg:+.1f} deg); deskew recommended.")

    # Composite quality score in [0, 1]
    sharpness_norm = float(np.clip((blur_score - blur_hard_cutoff) / max(1.0, 220.0 - blur_hard_cutoff), 0.0, 1.0))
    contrast_norm = float(np.clip(contrast_score / 0.65, 0.0, 1.0))
    res_norm = float(np.clip((min(width, height) - 250.0) / 650.0, 0.0, 1.0))
    skew_norm = float(np.clip(1.0 - abs(skew_deg) / 15.0, 0.0, 1.0))
    ink_norm = 0.0 if (ink_density < min_ink_density or ink_density > max_ink_density) else 1.0

    quality_score = round(
        ink_norm * (0.45 * sharpness_norm + 0.25 * contrast_norm + 0.15 * res_norm + 0.15 * skew_norm),
        4,
    )
    if is_unreadable:
        quality_score = min(quality_score, 0.20)

    return ScanQualityReport(
        width=width,
        height=height,
        blur_score=round(blur_score, 2),
        contrast_score=round(contrast_score, 4),
        clipping_fraction=round(clipping_fraction, 4),
        ink_density=round(ink_density, 4),
        estimated_skew_deg=skew_deg,
        quality_score=quality_score,
        is_unreadable=is_unreadable,
        issues=issues,
    )


def enhance_document_image(image: Image.Image, scan_report: ScanQualityReport | None = None) -> Image.Image:
    """Create a deskewed, contrast-normalized, gently sharpened copy for Layer 3 perturbation re-read."""
    rgb = image.convert("RGB")
    if scan_report is not None and abs(scan_report.estimated_skew_deg) >= 2.0:
        rgb = rgb.rotate(
            -scan_report.estimated_skew_deg,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=(255, 255, 255),
        )
    enhanced = ImageOps.autocontrast(rgb, cutoff=1)
    needs_sharpening = (
        scan_report is None
        or scan_report.blur_score < 120.0
        or scan_report.quality_score < 0.90
    )
    if needs_sharpening:
        enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=1.0, percent=70, threshold=3))
    return enhanced
