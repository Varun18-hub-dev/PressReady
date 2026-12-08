"""AI bleed: extend artwork past the trim line so a slightly-off cut doesn't leave white slivers.

A page exported without bleed ends exactly at the trim. PressReady renders the page in CMYK, lets
Stable Diffusion's inpainting model (stable-diffusion-v1-5/stable-diffusion-inpainting, run with
Hugging Face diffusers in fp16 on a GPU) paint the missing strip outside the trim, and builds a new
page: the generated strip underneath, the original vector page on top, TrimBox/BleedBox set. Content
inside the trim is untouched.

Stable Diffusion needs a CUDA GPU (pip install pressready[bleed]). Without one, the fix falls back to
stretching the edge pixels outward, the classic automatic bleed, and says so.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pymupdf

SD_MODEL = os.environ.get("PRESSREADY_SD_MODEL", "stable-diffusion-v1-5/stable-diffusion-inpainting")
SD_UNET = os.environ.get("PRESSREADY_SD_UNET", "")   # folder with a fine-tuned UNet, if any
# The fine-tuned UNet was trained with an empty prompt; the stock model gets a descriptive one.
SD_PROMPT = os.environ.get("PRESSREADY_SD_PROMPT",
                           "" if SD_UNET else "seamless continuation of the surrounding image, same colors and texture")
SD_NEGATIVE = "text, letters, watermark, logo, border, frame, new objects"
SD_STEPS = 25
SD_GUIDANCE = 3.0
# How much Stable Diffusion may change the first guess (the stretched edge): 1.0 = paint from pure noise,
# lower = keep the stretched colours and only add plausible texture. Tuned on DIV2K validation photos
# (benchmarks/bleed_tune.py); can be overridden for experiments.
SD_STRENGTH = float(os.environ.get("PRESSREADY_SD_STRENGTH", "0.5"))
SD_SIZE = 512      # resolution SD 1.5 was trained at; smaller windows are scaled up to it
PT_PER_MM = 72 / 25.4


@lru_cache(maxsize=1)
def _pipe():
    """The SD inpainting pipeline on the GPU, or None when there is no CUDA GPU or no diffusers."""
    try:
        import torch
        from diffusers import AutoPipelineForInpainting
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    extra = {}
    if SD_UNET:  # our fine-tuned UNet (training/finetune_sd_bleed.py)
        from diffusers import UNet2DConditionModel
        extra["unet"] = UNet2DConditionModel.from_pretrained(SD_UNET, torch_dtype=torch.float16)
    pipe = AutoPipelineForInpainting.from_pretrained(SD_MODEL, torch_dtype=torch.float16, variant="fp16",
                                                     safety_checker=None, requires_safety_checker=False, **extra)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda")


def ai_available() -> bool:
    return _pipe() is not None


def _inpaint(img: np.ndarray, mask: np.ndarray, seed: int = 0, strength: float | None = None,
             prompt: str | None = None) -> np.ndarray:
    """Stable Diffusion inpainting on a square S×S×3 uint8 window; mask > 0 = paint.

    The window already holds a first guess in the masked part (the stretched edge); with strength < 1
    SD starts from that guess plus some noise instead of from pure noise, so it refines rather than invents.
    """
    import cv2
    import torch
    from PIL import Image

    s = img.shape[0]
    if s != SD_SIZE:
        img = cv2.resize(img, (SD_SIZE, SD_SIZE), interpolation=cv2.INTER_CUBIC)
        mask = cv2.resize(mask, (SD_SIZE, SD_SIZE), interpolation=cv2.INTER_NEAREST)
    out = _pipe()(prompt=SD_PROMPT if prompt is None else prompt, negative_prompt=SD_NEGATIVE,
                  image=Image.fromarray(img), mask_image=Image.fromarray(((mask > 0) * 255).astype(np.uint8)),
                  height=SD_SIZE, width=SD_SIZE, num_inference_steps=SD_STEPS, guidance_scale=SD_GUIDANCE,
                  strength=SD_STRENGTH if strength is None else strength,
                  generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    out = np.asarray(out.convert("RGB"), np.uint8)
    if s != SD_SIZE:
        out = cv2.resize(out, (s, s), interpolation=cv2.INTER_AREA)
    return out


def extend(img: np.ndarray, b: int, use_ai: bool = True, window: int = 512, **sd) -> np.ndarray:
    """Return `img` (H×W×3 uint8) grown by `b` pixels on every side, the new border painted in.

    Stable Diffusion runs on 512 px square windows that straddle the border, walking around the page;
    each window sees mostly real artwork plus the strip to fill, and later windows see what earlier
    ones painted, so corners and window joins line up. Cost grows with the page's perimeter, not its
    area. Flat-colour stretches are filled directly; only real detail goes to the network.
    """
    import cv2

    canvas = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_REPLICATE)
    if not use_ai or _pipe() is None:
        return canvas
    H, W = canvas.shape[:2]
    mask = np.ones((H, W), np.uint8)
    mask[b:H - b, b:W - b] = 0
    S = min(window, H, W)
    step = S - 64

    def starts(n):
        s = list(range(0, max(n - S, 0) + 1, step))
        return s if s[-1] == n - S else s + [n - S]

    spots = {(0, x) for x in starts(W)} | {(H - S, x) for x in starts(W)}
    spots |= {(y, 0) for y in starts(H)} | {(y, W - S) for y in starts(H)}
    for y, x in sorted(spots):
        win = mask[y:y + S, x:x + S]
        if not win.any():
            continue
        known = canvas[y:y + S, x:x + S][win == 0]
        if known.size and np.ptp(known, axis=0).max() <= 2:   # flat colour: nothing for the network to do
            canvas[y:y + S, x:x + S][win > 0] = np.median(known, axis=0).astype(np.uint8)
            win[:] = 0
            continue
        out = _inpaint(np.ascontiguousarray(canvas[y:y + S, x:x + S]), win, **sd)
        sel = win > 0
        canvas[y:y + S, x:x + S][sel] = out[sel]
        win[:] = 0
    return canvas


def extend_cmyk(cmyk: np.ndarray, b: int, use_ai: bool = True) -> np.ndarray:
    """Grow a CMYK raster. Stable Diffusion expects RGB-like input, so it paints the C/M/Y planes (as
    255 - ink, which looks like R/G/B) and the K plane separately; colors never leave CMYK."""
    cmy = extend(255 - cmyk[..., :3], b, use_ai)
    k = extend(np.repeat(255 - cmyk[..., 3:], 3, axis=2), b, use_ai).mean(axis=2, keepdims=True)
    return np.concatenate([255 - cmy, 255 - k.round().astype(np.uint8)], axis=2)


@dataclass
class BleedFix:
    page: int
    bleed_before_mm: float
    bleed_after_mm: float
    method: str  # "stable-diffusion", "stretch (no GPU)", "white" (artwork stops short of the edge), "skipped: ..."


def is_generated(doc: pymupdf.Document, xref: int) -> bool:
    """True for the bleed strip PressReady added (so checks don't report it as customer artwork)."""
    return bool(xref) and doc.xref_get_key(xref, "PressReadyBleed")[1] == "true"


def _has_key(doc, xref, key):
    return doc.xref_get_key(xref, key)[0] != "null"


def _current_bleed_mm(doc, page) -> tuple[pymupdf.Rect, float]:
    trim = page.trimbox if _has_key(doc, page.xref, "TrimBox") else page.mediabox
    outer = page.bleedbox if _has_key(doc, page.xref, "BleedBox") else page.mediabox
    m = min(trim.x0 - outer.x0, trim.y0 - outer.y0, outer.x1 - trim.x1, outer.y1 - trim.y1)
    return trim, (m / PT_PER_MM if _has_key(doc, page.xref, "TrimBox") else 0.0)


def fix_bleed(doc: pymupdf.Document, bleed_mm: float = 3.0, dpi: int = 150, use_ai: bool = True,
              tolerance_mm: float = 0.05) -> tuple[pymupdf.Document, list[BleedFix]]:
    """Return a new document where every page has `bleed_mm` of bleed, and what was done per page.

    A page with no TrimBox is assumed to be exactly the finished size (the usual way bleed goes missing).
    """
    out = pymupdf.open()
    fixes = []
    for page in doc:
        pno = page.number + 1
        trim, have = _current_bleed_mm(doc, page)
        if have + tolerance_mm >= bleed_mm:
            out.insert_pdf(doc, from_page=page.number, to_page=page.number)
            continue
        if page.rotation:
            out.insert_pdf(doc, from_page=page.number, to_page=page.number)
            fixes.append(BleedFix(pno, round(have, 2), round(have, 2), "skipped: rotated page"))
            continue

        b_pt = bleed_mm * PT_PER_MM
        b_px = math.ceil(bleed_mm / 25.4 * dpi)
        pix = page.get_pixmap(dpi=dpi, clip=trim, colorspace=pymupdf.csCMYK, annots=False)
        cmyk = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 4)
        edge = np.concatenate([cmyk[:b_px * 2].reshape(-1, 4), cmyk[-b_px * 2:].reshape(-1, 4),
                               cmyk[:, :b_px * 2].reshape(-1, 4), cmyk[:, -b_px * 2:].reshape(-1, 4)])
        reaches_edge = (edge.max(axis=1) > 8).mean() > 0.02    # more than 2% of the edge band has ink

        new = out.new_page(width=trim.width + 2 * b_pt, height=trim.height + 2 * b_pt)
        inner = pymupdf.Rect(b_pt, b_pt, b_pt + trim.width, b_pt + trim.height)
        if reaches_edge:
            grown = extend_cmyk(cmyk, b_px, use_ai)
            # The page itself is drawn on top, so blank the middle (keeps the file small); leave a few pixels
            # of overlap inside the trim so rounding can never open a hairline gap at the cut.
            m = b_px + 4
            grown[m:-m, m:-m] = 0
            strip = pymupdf.Pixmap(pymupdf.csCMYK, grown.shape[1], grown.shape[0], grown.tobytes(), False)
            xref = new.insert_image(new.rect, pixmap=strip)
            out.xref_set_key(xref, "PressReadyBleed", "true")   # checks skip the strip we generated
        new.show_pdf_page(inner, doc, page.number, clip=trim)
        new.set_trimbox(inner)
        new.set_bleedbox(new.mediabox)
        if not reaches_edge:
            method = "white"
        else:
            method = "stable-diffusion" if use_ai and _pipe() is not None else "stretch (no GPU for Stable Diffusion)"
        fixes.append(BleedFix(pno, round(have, 2), bleed_mm, method))
    return out, fixes
