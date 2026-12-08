"""Safe-zone check: important content that is too close to the cut line.

Guillotines and trimmers drift by a millimetre or two, so print shops keep text, logos
and codes a few millimetres inside the trim line (the *safe zone*). Anything closer
may be cut off; anything crossing the trim certainly will be.

What counts as important content, and how it is found:

    vector text    exact positions from the PDF's text layer
    text in images found with a deep-learning OCR model (RapidOCR: DBNet text detection
                   + CRNN recognition, run with ONNX Runtime). Rules cannot see this text:
                   to the PDF it is just pixels in a photo or a scanned flyer.
    QR codes       found on the rendered page with OpenCV's QR detector

The OCR step is optional (``pip install pressready[ocr]``). Without it, text inside
images is not checked and the report says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pymupdf

from .bleed import is_generated

PT_PER_MM = 72 / 25.4


@dataclass
class Item:
    kind: str                     # "text" | "image-text" | "qr"
    rect: pymupdf.Rect            # page coordinates, points
    label: str = ""
    source: str = "pdf"           # "pdf" | "ocr" | "detector"
    score: float = 1.0


# ----------------------------------------------------------------- detection

def vector_text(page: pymupdf.Page) -> list[Item]:
    """One item per text line from the PDF's own text layer."""
    items = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            if text:
                items.append(Item("text", pymupdf.Rect(line["bbox"]), text[:60]))
    return items


@lru_cache(maxsize=1)
def _ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    return RapidOCR()


def ocr_available() -> bool:
    return _ocr_engine() is not None


def _render(page: pymupdf.Page, dpi: int, clip: pymupdf.Rect | None = None) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)


def image_text(page: pymupdf.Page, dpi: int = 150, min_conf: float = 0.6) -> list[Item]:
    """Text baked into placed images, found with OCR on each image's area of the page."""
    engine = _ocr_engine()
    if engine is None:
        return []
    items: list[Item] = []
    seen = set()
    import cv2

    border = 24                                   # px of padding added around each crop
    for info in page.get_image_info(xrefs=True):
        if is_generated(page.parent, info["xref"]):
            continue
        img_rect = pymupdf.Rect(info["bbox"]) & page.rect
        key = tuple(round(v, 1) for v in img_rect)
        if img_rect.is_empty or img_rect.width < 20 or img_rect.height < 8 or key in seen:
            continue
        seen.add(key)
        # Text detectors miss words that touch the edge of the crop, and banners often run
        # text right up to the image border. So read a slightly larger area and pad it.
        clip = (img_rect + (-6, -6, 6, 6)) & page.rect
        crop = cv2.copyMakeBorder(_render(page, dpi, clip), border, border, border, border, cv2.BORDER_REPLICATE)
        result, _ = engine(crop)
        words = []
        for box, text, conf in result or []:
            conf = float(conf)
            if conf < min_conf or len(text.strip()) < 2:
                continue
            pts = np.asarray(box, float)
            words.append(Item("image-text", pymupdf.Rect(pts[:, 0].min(), pts[:, 1].min(),
                                                         pts[:, 0].max(), pts[:, 1].max()),
                              text.strip()[:60], "ocr", conf))
        edges = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), 60, 160) > 0
        for line in _merge_lines(words):
            r = _extend_line(line.rect, edges)
            k = 72.0 / dpi
            line.rect = pymupdf.Rect((r.x0 - border) * k + clip.x0, (r.y0 - border) * k + clip.y0,
                                     (r.x1 - border) * k + clip.x0, (r.y1 - border) * k + clip.y0)
            # The padding copies edge pixels outward; text can't extend past its image or the page.
            line.rect &= img_rect
            if not line.rect.is_empty:
                items.append(line)
    return items


def _extend_line(r: pymupdf.Rect, edges: np.ndarray, reach: float = 1.6) -> pymupdf.Rect:
    """OCR often drops the first or last short word of a line (a number, a single letter),
    and at the trim that is exactly the part that matters. Extend the line along its own
    row through adjacent ink, by at most ``reach`` line-heights on each side."""
    h, w = edges.shape
    y0, y1 = max(0, int(r.y0)), min(h, int(np.ceil(r.y1)))
    if y1 <= y0:
        return r
    ink = edges[y0:y1].any(axis=0)
    limit = int(reach * (y1 - y0))
    gap = int(0.6 * (y1 - y0))                      # allow a word space

    def walk(start, step):
        last, x = start, start
        while 0 <= x < w and abs(x - start) <= limit and abs(x - last) <= gap:
            if ink[x]:
                last = x
            x += step
        return last

    x1 = walk(min(w - 1, int(r.x1)), +1)
    x0 = walk(max(0, int(r.x0)), -1)
    return pymupdf.Rect(min(r.x0, x0), r.y0, max(r.x1, x1 + 1), r.y1)


def _merge_lines(items: list[Item]) -> list[Item]:
    """OCR returns words; join words on the same line into one item, left to right."""
    out: list[Item] = []
    for it in sorted(items, key=lambda i: i.rect.x0):
        for o in out:
            r = o.rect
            v_overlap = min(r.y1, it.rect.y1) - max(r.y0, it.rect.y0)
            gap = it.rect.x0 - r.x1
            if v_overlap > 0.5 * min(r.height, it.rect.height) and -2 <= gap <= 1.5 * r.height:
                o.rect = r | it.rect
                o.label = f"{o.label} {it.label}"[:60]
                o.score = min(o.score, it.score)
                break
        else:
            out.append(Item(it.kind, pymupdf.Rect(it.rect), it.label, it.source, it.score))
    return out


def _detect_qr(gray: np.ndarray) -> list[np.ndarray]:
    import cv2

    det = cv2.QRCodeDetector()
    ok, points = det.detectMulti(gray)
    if ok and points is not None:
        return [np.asarray(q, float).reshape(-1, 2) for q in points]
    ok, single = det.detect(gray)
    return [np.asarray(single, float).reshape(-1, 2)] if ok and single is not None else []


def qr_codes(page: pymupdf.Page, dpi: int = 200) -> list[Item]:
    """QR codes on the whole rendered page, plus a closer look inside each placed image
    (at higher resolution, with padding), where small codes are often missed."""
    import cv2

    found: list[pymupdf.Rect] = []
    for quad in _detect_qr(cv2.cvtColor(_render(page, dpi), cv2.COLOR_RGB2GRAY)):
        q = quad * 72.0 / dpi
        found.append(pymupdf.Rect(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()))
    hi, pad = 300, 32
    for info in page.get_image_info(xrefs=True):
        if is_generated(page.parent, info["xref"]):
            continue
        clip = (pymupdf.Rect(info["bbox"]) + (-6, -6, 6, 6)) & page.rect
        if clip.is_empty or clip.width < 20 or clip.height < 20:
            continue
        gray = cv2.cvtColor(_render(page, hi, clip), cv2.COLOR_RGB2GRAY)
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        for quad in _detect_qr(gray):
            q = (quad - pad) * 72.0 / hi
            r = pymupdf.Rect(q[:, 0].min() + clip.x0, q[:, 1].min() + clip.y0,
                             q[:, 0].max() + clip.x0, q[:, 1].max() + clip.y0)
            if not any(_overlap(r, f) > 0.5 for f in found):
                found.append(r)
    return [Item("qr", r, "QR code", "detector") for r in found]


def find_items(page: pymupdf.Page, use_ocr: bool = True, dpi: int = 150) -> list[Item]:
    items = vector_text(page)
    codes = qr_codes(page, dpi)
    items += codes
    if use_ocr:
        for it in image_text(page, dpi):
            # OCR reads noise inside QR codes; and vector text over an image is already known.
            if any(_overlap(it.rect, c.rect) > 0.3 for c in codes):
                continue
            if any(_overlap(it.rect, v.rect) > 0.5 for v in items if v.kind == "text"):
                continue
            items.append(it)
    return items


def _overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    return inter.get_area() / max(min(a.get_area(), b.get_area()), 1e-6)


# ----------------------------------------------------------------- classification

@dataclass
class Placement:
    status: str                   # "cut" | "margin" | "safe"
    distance_mm: float            # signed distance to the trim: negative = past the trim


def place(rect: pymupdf.Rect, trim: pymupdf.Rect, margin_mm: float, tolerance_mm: float = 0.25) -> Placement:
    """Where an item sits relative to the trim line and the safe zone inside it."""
    gaps_pt = (rect.x0 - trim.x0, rect.y0 - trim.y0, trim.x1 - rect.x1, trim.y1 - rect.y1)
    d = min(gaps_pt) / PT_PER_MM
    if d < -tolerance_mm:
        return Placement("cut", d)
    if d < margin_mm - tolerance_mm:
        return Placement("margin", d)
    return Placement("safe", d)


def trim_box(doc: pymupdf.Document, page: pymupdf.Page) -> pymupdf.Rect:
    has_trim = doc.xref_get_key(page.xref, "TrimBox")[0] != "null"
    return page.trimbox if has_trim else page.mediabox
