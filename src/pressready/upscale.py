"""AI upscaling for low-resolution images, and a PDF auto-fix that uses it.

The models are Real-ESRGAN's compact network (SRVGGNetCompact, 1.2 M parameters), one for 2x and one
for 4x, trained on DIV2K for fidelity (L1 loss) instead of the original GAN objective: a print shop must reproduce the customer's
photo, not invent texture. It runs on CPU through ONNX Runtime, tile by tile so memory stays bounded.
See benchmarks/upscale_benchmark.py for how it compares to bicubic and Lanczos resizing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np
import pymupdf

from .bleed import is_generated

SCALE = 4          # the most the models can add
SCALES = (2, 4)    # a 2x model for images that only need a little help, a 4x model for the rest


@lru_cache(maxsize=2)
def _session(scale: int = 4):
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    path = resources.files("pressready").joinpath("models", f"pressready-sr-x{scale}.onnx")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def available() -> bool:
    return _session() is not None


def upscale(rgb: np.ndarray, tile: int = 128, overlap: int = 16, scale: int = 4) -> np.ndarray:
    """Upscale an H×W×3 uint8 RGB image 2× or 4× with the network. Tiles overlap so seams don't show."""
    sess = _session(scale)
    SCALE = scale
    if sess is None:
        raise RuntimeError("AI upscaling needs onnxruntime: pip install pressready[ai]")
    pad = 8  # mirror the edges so the network doesn't see a black border (zero padding)
    rgb = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    h, w = rgb.shape[:2]
    x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = np.zeros((3, h * SCALE, w * SCALE), np.float32)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            # Run on the tile plus a margin, keep only the centre.
            ty0, tx0 = max(y0 - overlap, 0), max(x0 - overlap, 0)
            ty1, tx1 = min(y0 + tile + overlap, h), min(x0 + tile + overlap, w)
            y = sess.run(None, {"input": x[:, :, ty0:ty1, tx0:tx1]})[0][0]
            oy, ox = (y0 - ty0) * SCALE, (x0 - tx0) * SCALE
            hh, ww = (min(y0 + tile, h) - y0) * SCALE, (min(x0 + tile, w) - x0) * SCALE
            out[:, y0 * SCALE:y0 * SCALE + hh, x0 * SCALE:x0 * SCALE + ww] = y[:, oy:oy + hh, ox:ox + ww]
    out = out[:, pad * SCALE:(h - pad) * SCALE, pad * SCALE:(w - pad) * SCALE]
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)


@dataclass
class Fix:
    page: int
    xref: int
    dpi_before: float
    dpi_after: float
    pixels_before: tuple[int, int]
    pixels_after: tuple[int, int]
    skipped: str = ""


def _placements(doc: pymupdf.Document) -> dict[int, tuple[int, float]]:
    """Lowest effective dpi of every image xref, and the first page it appears on."""
    worst: dict[int, tuple[int, float]] = {}
    for page in doc:
        for info in page.get_image_info(xrefs=True):
            a, b, c, d, _, _ = info["transform"]
            w_pt, h_pt = math.hypot(a, b), math.hypot(c, d)
            if not info["xref"] or w_pt < 1 or h_pt < 1 or is_generated(doc, info["xref"]):
                continue
            dpi = min(info["width"] / (w_pt / 72), info["height"] / (h_pt / 72))
            if info["xref"] not in worst or dpi < worst[info["xref"]][1]:
                worst[info["xref"]] = (page.number + 1, dpi)
    return worst


def fix_low_res(doc: pymupdf.Document, below_dpi: float = 300, target_dpi: float = 300,
                jpeg_quality: int = 92) -> list[Fix]:
    """Replace every image placed below `below_dpi` with an AI-upscaled version (in place).

    Images that need at most 2× use the 2× model, the rest the 4× one; if that overshoots
    `target_dpi` the result is resized down to it, so files don't grow more than needed. CMYK images and images with transparency are
    left alone and reported as skipped: the model works on RGB and a round-trip would shift colors.
    """
    import cv2

    fixes = []
    for xref, (pno, dpi) in sorted(_placements(doc).items()):
        if dpi >= below_dpi:
            continue
        pix = pymupdf.Pixmap(doc, xref)
        before = (pix.width, pix.height)
        fix = Fix(pno, xref, round(dpi), round(dpi), before, before)
        if pix.alpha or doc.xref_get_key(xref, "SMask")[0] != "null":
            fix.skipped = "has transparency"
        elif pix.n not in (1, 3):
            fix.skipped = "CMYK image (upscaling would round-trip its colors through RGB)"
        if fix.skipped:
            fixes.append(fix)
            continue

        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        gray = pix.n == 1
        factor = min(SCALE, target_dpi / dpi)
        scale = 2 if factor <= 2 else 4      # smallest model that reaches the target
        big = upscale(np.repeat(img, 3, axis=2) if gray else img, scale=scale)
        if factor < scale:  # overshoot: bring it back to the target resolution
            size = (math.ceil(pix.width * factor), math.ceil(pix.height * factor))
            big = cv2.resize(big, size, interpolation=cv2.INTER_AREA)
        if gray:
            data = cv2.imencode(".jpg", cv2.cvtColor(big, cv2.COLOR_RGB2GRAY),
                                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])[1]
        else:
            data = cv2.imencode(".jpg", cv2.cvtColor(big, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])[1]
        doc[pno - 1].replace_image(xref, stream=data.tobytes())
        fix.pixels_after = (big.shape[1], big.shape[0])
        fix.dpi_after = round(min(dpi * big.shape[1] / pix.width, dpi * big.shape[0] / pix.height))
        fixes.append(fix)
    return fixes
