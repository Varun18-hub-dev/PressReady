import pymupdf
import pytest

from pressready import Profile, preflight, safezone
from pressready.checks import Severity

MM = 72 / 25.4
TRIM = pymupdf.Rect(0, 0, 210 * MM, 297 * MM)


@pytest.mark.parametrize("gap_mm,status", [(10, "safe"), (3.1, "safe"), (1.5, "margin"), (-1.5, "cut")])
def test_place(gap_mm, status):
    rect = pymupdf.Rect(gap_mm * MM, 50 * MM, 60 * MM, 60 * MM)
    assert safezone.place(rect, TRIM, margin_mm=3.0).status == status


def _safe_issues(report):
    return [i for i in report.issues if i.check == "safe-zone" and i.page == 2]


def test_bad_job_safe_zone_with_ocr(bad_pdf):
    issues = _safe_issues(preflight(bad_pdf))
    kinds = {(i.detail["kind"], i.severity) for i in issues}
    assert ("text", Severity.WARN) in kinds                  # footer 1.7 mm from the trim
    assert ("qr", Severity.WARN) in kinds                    # QR code in the margin
    assert ("image-text", Severity.ERROR) in kinds           # banner text past the trim, found by OCR
    banner = next(i for i in issues if i.detail["kind"] == "image-text")
    assert "4455" in banner.message and banner.detail["found_by"] == "ocr"


def test_rules_only_cannot_see_text_in_images(bad_pdf):
    issues = _safe_issues(preflight(bad_pdf, Profile(ocr=False)))
    assert {i.detail["kind"] for i in issues} == {"text", "qr"}


def test_good_job_has_no_safe_zone_issues(good_pdf):
    assert not [i for i in preflight(good_pdf).issues if i.check == "safe-zone"]


def test_margin_setting_is_respected(bad_pdf):
    loose = _safe_issues(preflight(bad_pdf, Profile(safe_margin_mm=1.0)))
    assert all(i.severity == Severity.ERROR for i in loose)  # only the cut banner is left


def test_ocr_lines_are_merged():
    words = [safezone.Item("image-text", pymupdf.Rect(x, 100, x + 40, 120), w, "ocr")
             for x, w in [(10, "CALL"), (55, "080"), (100, "4455")]]
    (line,) = safezone._merge_lines(words)
    assert line.label == "CALL 080 4455" and line.rect.x1 == 140
