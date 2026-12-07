import numpy as np
import pymupdf
import pytest

from pressready import preflight, samples, upscale
from pressready.checks import Severity

pytestmark = pytest.mark.skipif(not upscale.available(), reason="onnxruntime not installed")


def test_upscale_is_4x_and_tiles_match_whole_image():
    img = samples._photo(96, 3)[:70, :90].copy()
    whole = upscale.upscale(img, tile=512)
    tiled = upscale.upscale(img, tile=32, overlap=16)
    assert whole.shape == (280, 360, 3) and whole.dtype == np.uint8
    # Overlapping tiles keep seams invisible: only tiny differences from boundary effects.
    assert np.abs(whole.astype(int) - tiled.astype(int)).mean() < 1.0


def test_flat_colour_stays_flat():
    img = np.full((32, 32, 3), (200, 60, 30), np.uint8)
    out = upscale.upscale(img)
    assert np.abs(out.astype(int) - (200, 60, 30)).max() <= 3


def test_fix_removes_resolution_error(bad_pdf, tmp_path):
    doc = pymupdf.open(bad_pdf)
    fixes = [f for f in upscale.fix_low_res(doc) if not f.skipped]
    (low, mid) = sorted(fixes, key=lambda f: f.dpi_before)
    assert (low.dpi_before, low.dpi_after) == (38, 152)         # 4x is the most the model can do
    assert mid.dpi_before == 169 and 300 <= mid.dpi_after <= 302  # resized back down to the target
    out = tmp_path / "fixed.pdf"
    doc.save(out)
    res = [i for i in preflight(out).issues if i.check == "image-resolution"]
    assert not [i for i in res if i.severity == Severity.ERROR]      # 38 dpi error is gone
    assert {i.detail["effective_dpi"] for i in res} == {152}           # still below the 300 recommendation


def test_cmyk_images_are_skipped_not_converted(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csCMYK, 50, 50, samples._photo(50, 4).tobytes(), 0)
    page.insert_image(pymupdf.Rect(0, 0, 300, 300), pixmap=pix)    # 12 dpi
    (fix,) = upscale.fix_low_res(doc)
    assert fix.skipped.startswith("CMYK") and fix.pixels_after == (50, 50)


def test_web_fix_returns_pdf():
    from fastapi.testclient import TestClient

    from pressready.web import app

    r = TestClient(app).post("/api/fix", data={"sample": "bad_job"})
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    assert "_fixed.pdf" in r.headers["content-disposition"]
    assert '"dpi_after": 152' in r.headers["x-pressready-fixes"]
