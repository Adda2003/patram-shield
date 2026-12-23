"""Unit tests for Layer 0 scan quality telemetry and image enhancement."""

from PIL import Image, ImageDraw, ImageFilter

from patram_shield.scan_quality import assess_scan_quality, enhance_document_image


def _make_crisp_doc() -> Image.Image:
    img = Image.new("RGB", (900, 1100), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 860, 120], fill=(20, 40, 80))
    for y in range(160, 960, 45):
        draw.rectangle([60, y, 820, y + 12], fill=(25, 25, 30))
    return img


def test_clean_vs_blurred_vs_blank_scan_quality():
    clean = _make_crisp_doc()
    clean_rep = assess_scan_quality(clean)
    assert clean_rep.is_unreadable is False
    assert clean_rep.quality_score > 0.65
    assert clean_rep.blur_score > 100.0

    heavily_blurred = clean.filter(ImageFilter.GaussianBlur(radius=9.0))
    blur_rep = assess_scan_quality(heavily_blurred)
    assert blur_rep.blur_score < clean_rep.blur_score * 0.25
    assert blur_rep.quality_score < clean_rep.quality_score

    blank = Image.new("RGB", (900, 1100), (255, 255, 255))
    blank_rep = assess_scan_quality(blank)
    assert blank_rep.is_unreadable is True
    assert any("blank" in issue.lower() for issue in blank_rep.issues)


def test_skew_detection_and_enhancement():
    clean = _make_crisp_doc()
    skewed = clean.rotate(7.0, expand=False, fillcolor=(255, 255, 255))
    rep = assess_scan_quality(skewed)
    assert abs(rep.estimated_skew_deg) >= 3.0

    enh = enhance_document_image(skewed, rep)
    assert enh.mode == "RGB"
    assert enh.size[0] >= skewed.size[0]
