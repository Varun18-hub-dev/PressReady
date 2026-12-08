import numpy as np
import pymupdf

from pressready import bleed, preflight

MM = 72 / 25.4


def test_extend_grows_every_side_and_keeps_the_middle():
    img = (np.random.default_rng(0).random((40, 60, 3)) * 255).astype(np.uint8)
    out = bleed.extend(img, 7, use_ai=False)
    assert out.shape == (54, 74, 3)
    assert (out[7:-7, 7:-7] == img).all()


def test_cmyk_stays_cmyk():
    cmyk = np.zeros((30, 30, 4), np.uint8)
    cmyk[..., 1] = 200                                   # a flat magenta page
    out = bleed.extend_cmyk(cmyk, 5, use_ai=False)
    assert out.shape == (40, 40, 4) and (out[..., 1] == 200).all() and (out[..., [0, 2, 3]] == 0).all()


def test_fix_bleed_clears_bleed_errors(bad_pdf, tmp_path):
    fixed, fixes = bleed.fix_bleed(pymupdf.open(bad_pdf), bleed_mm=3, use_ai=False)
    assert [(f.page, f.bleed_before_mm, f.bleed_after_mm) for f in fixes] == [(1, 0.0, 3.0), (2, 1.0, 3.0)]
    assert fixes[1].method.startswith("stretch")        # page 2's background runs to the edge
    out = tmp_path / "fixed.pdf"
    fixed.save(out)
    issues = preflight(out).issues
    assert not [i for i in issues if i.check == "bleed"]
    # The generated strip is not reported as a low-res or RGB customer image.
    p2 = [i for i in issues if i.page == 2 and i.check.startswith("image")]
    assert len(p2) == len([i for i in preflight(bad_pdf).issues if i.page == 2 and i.check.startswith("image")])


def test_artwork_inside_the_trim_is_unchanged(bad_pdf):
    src = pymupdf.open(bad_pdf)
    fixed, _ = bleed.fix_bleed(src, bleed_mm=3, use_ai=False)
    a = src[1].get_pixmap(dpi=72, clip=src[1].trimbox)
    b = fixed[1].get_pixmap(dpi=72, clip=fixed[1].trimbox)
    da = np.frombuffer(a.samples, np.uint8).reshape(a.height, a.width, a.n).astype(int)
    db = np.frombuffer(b.samples, np.uint8).reshape(b.height, b.width, b.n).astype(int)
    h, w = min(da.shape[0], db.shape[0]), min(da.shape[1], db.shape[1])   # 1 px rounding of the clip
    assert np.abs(da[:h, :w] - db[:h, :w])[2:-2, 2:-2].mean() < 1.0


def test_page_with_enough_bleed_is_left_alone(good_pdf):
    src = pymupdf.open(good_pdf)
    fixed, fixes = bleed.fix_bleed(src, bleed_mm=3, use_ai=False)
    assert fixes == [] and fixed[0].rect == src[0].rect
