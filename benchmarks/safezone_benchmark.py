"""Benchmark the safe-zone check on generated pages with known answers.

    python benchmarks/safezone_benchmark.py --pages 60

Each page has a 3 mm bleed and 5-7 items: vector text, text baked into an image, or a
QR code. Each item is placed at a known distance from the trim:

    safe     4 mm or more inside the trim        -> should not be flagged
    margin   0.8-2.0 mm inside the trim          -> should be flagged as too close
    cut      crossing the trim by 1.0-2.5 mm     -> should be flagged as cut

Pages also carry photo-like images with no text, so OCR false positives are counted.
The check runs twice: rules only (PDF text layer + QR detector) and with OCR.
Results go to benchmarks/results/safezone.md and .json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from pressready.checks import Profile, check_safe_zone

MM = 72 / 25.4
A4 = (210 * MM, 297 * MM)
BLEED = 3 * MM
WORDS = ["SALE", "OPEN", "FRESH", "MENU", "CALL", "VISIT", "TODAY", "OFFER", "STUDIO", "COFFEE", "BOOK", "NOW",
         "SPRING", "EVENT", "DESIGN", "PRINT", "CITY", "MARKET", "LIVE", "MUSIC"]
FONT = pymupdf.Font("cjk")


def _phrase(rng) -> str:
    return " ".join(rng.choice(WORDS, size=int(rng.integers(2, 4)))) + " " + str(int(rng.integers(10, 99)))


def _photo(rng, w, h) -> np.ndarray:
    small = (rng.random((max(2, h // 30), max(2, w // 30), 3)) * 255).astype(np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (0, 0), 4)


def _text_image(text: str, height_px: int):
    """Image whose text fills it, with ~0.8 mm padding; returns image and the text box in px."""
    scale, thick = height_px / 30.0, max(2, height_px // 18)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    pad = int(height_px * 0.12)
    w, h = tw + 2 * pad, th + base + 2 * pad
    bg = (int(30 + 60 * np.random.rand()), 40, 90)
    img = np.full((h, w, 3), bg, np.uint8)
    cv2.putText(img, text, (pad, pad + th), cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return img, (pad, pad, pad + tw, pad + th + base)


def _qr_image(data: str, px: int):
    code = cv2.QRCodeEncoder.create().encode(data)
    ys, xs = np.nonzero(code == 0)
    img = cv2.resize(code, (px, px), interpolation=cv2.INTER_NEAREST)
    s = px / code.shape[0]
    return np.repeat(img[..., None], 3, axis=2), (xs.min() * s, ys.min() * s, (xs.max() + 1) * s, (ys.max() + 1) * s)


def _target_distance(rng, status) -> float:
    return {"safe": rng.uniform(4, 40), "margin": rng.uniform(0.8, 2.0), "cut": -rng.uniform(1.0, 2.5)}[status] * MM


def _position(rng, trim: pymupdf.Rect, w: float, h: float, d: float, status: str):
    """Top-left of a w x h box whose nearest trim edge is at signed distance d."""
    if status == "safe":
        x = rng.uniform(trim.x0 + d, max(trim.x0 + d, trim.x1 - d - w))
        y = rng.uniform(trim.y0 + d, max(trim.y0 + d, trim.y1 - d - h))
        return x, y
    edge = rng.choice(["left", "right", "top", "bottom"])
    lo_x, hi_x = trim.x0 + 6 * MM, trim.x1 - 6 * MM - w
    lo_y, hi_y = trim.y0 + 6 * MM, trim.y1 - 6 * MM - h
    if edge == "left":
        return trim.x0 + d, rng.uniform(lo_y, hi_y)
    if edge == "right":
        return trim.x1 - d - w, rng.uniform(lo_y, hi_y)
    if edge == "top":
        return rng.uniform(lo_x, hi_x), trim.y0 + d
    return rng.uniform(lo_x, hi_x), trim.y1 - d - h


def make_page(doc, rng):
    page = doc.new_page(width=A4[0] + 2 * BLEED, height=A4[1] + 2 * BLEED)
    trim = pymupdf.Rect(BLEED, BLEED, BLEED + A4[0], BLEED + A4[1])
    page.set_trimbox(trim)
    page.set_bleedbox(page.mediabox)
    page.draw_rect(page.mediabox, fill=tuple(rng.uniform(0.85, 1.0, 3)), color=None)
    occupied: list[pymupdf.Rect] = []
    truth = []

    def free(r):
        return all(not (r + (-4, -4, 4, 4)).intersects(o) for o in occupied)

    # distractor photos (no text)
    for _ in range(int(rng.integers(1, 3))):
        for _try in range(30):
            w, h = rng.uniform(40, 80) * MM, rng.uniform(30, 60) * MM
            x, y = rng.uniform(trim.x0 + 10 * MM, trim.x1 - 10 * MM - w), rng.uniform(trim.y0 + 10 * MM, trim.y1 - 10 * MM - h)
            r = pymupdf.Rect(x, y, x + w, y + h)
            if free(r):
                img = _photo(rng, int(w / 72 * 150), int(h / 72 * 150))
                page.insert_image(r, pixmap=pymupdf.Pixmap(pymupdf.csRGB, img.shape[1], img.shape[0], img.tobytes(), 0))
                occupied.append(r)
                break

    for _ in range(int(rng.integers(5, 8))):
        kind = rng.choice(["text", "image-text", "qr"], p=[0.4, 0.4, 0.2])
        status = rng.choice(["safe", "margin", "cut"])
        for _try in range(60):
            d = _target_distance(rng, status)
            if kind == "text":
                text, size = _phrase(rng), float(rng.uniform(9, 20))
                tw = FONT.text_length(text, fontsize=size)
                asc, desc = FONT.ascender * size, -FONT.descender * size
                bw, bh = tw, asc + desc
                x, y = _position(rng, trim, bw, bh, d, status)
                box = pymupdf.Rect(x, y, x + bw, y + bh)
                if not free(box):
                    continue
                tw_ = pymupdf.TextWriter(page.rect, color=(0, 0, 0))
                tw_.append((x, y + asc), text, font=FONT, fontsize=size)
                tw_.write_text(page)
                # ground truth = the line box exactly as the PDF reports it
                line = [l for b in page.get_text("dict", clip=box + (-1, -1, 1, 1))["blocks"]
                        for l in b.get("lines", [])]
                gt = pymupdf.Rect(line[-1]["bbox"]) if line else box
            elif kind == "image-text":
                text = _phrase(rng)
                h_mm = rng.uniform(7, 14)
                img, (tx0, ty0, tx1, ty1) = _text_image(text, int(h_mm / 25.4 * 300))
                s = 72 / 300
                bw, bh = (tx1 - tx0) * s, (ty1 - ty0) * s
                x, y = _position(rng, trim, bw, bh, d, status)
                gt = pymupdf.Rect(x, y, x + bw, y + bh)
                r = pymupdf.Rect(x - tx0 * s, y - ty0 * s, x - tx0 * s + img.shape[1] * s, y - ty0 * s + img.shape[0] * s)
                if not free(r) or not _inside(r, page.rect):
                    continue
                page.insert_image(r, pixmap=pymupdf.Pixmap(pymupdf.csRGB, img.shape[1], img.shape[0], img.tobytes(), 0))
                box = r
            else:
                size_mm = rng.uniform(16, 24)
                px = int(size_mm / 25.4 * 300)
                img, (qx0, qy0, qx1, qy1) = _qr_image(f"https://example.com/{int(rng.integers(1e6))}", px)
                s = 72 / 300
                bw, bh = (qx1 - qx0) * s, (qy1 - qy0) * s
                x, y = _position(rng, trim, bw, bh, d, status)
                gt = pymupdf.Rect(x, y, x + bw, y + bh)
                r = pymupdf.Rect(x - qx0 * s, y - qy0 * s, x - qx0 * s + px * s, y - qy0 * s + px * s)
                if not free(r) or not _inside(r, page.rect):
                    continue
                page.insert_image(r, pixmap=pymupdf.Pixmap(pymupdf.csRGB, px, px, img.tobytes(), 0))
                box = r
            occupied.append(box)
            truth.append({"kind": str(kind), "status": str(status), "rect": gt})
            break
    return page, truth


def _inside(r, outer, eps=0.01) -> bool:
    return r.x0 >= outer.x0 - eps and r.y0 >= outer.y0 - eps and r.x1 <= outer.x1 + eps and r.y1 <= outer.y1 + eps


def _overlap(a, b) -> float:
    inter = a & b
    return 0.0 if inter.is_empty else inter.get_area() / max(min(a.get_area(), b.get_area()), 1e-6)


def evaluate(pages: int, seed: int, ocr: bool) -> dict:
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    doc = pymupdf.open()
    stats = {k: {"at_risk": 0, "found": 0, "status_ok": 0, "safe": 0, "safe_flagged": 0}
             for k in ("text", "image-text", "qr")}
    flags = extra_flags = 0
    t0 = time.time()
    for _ in range(pages):
        page, truth = make_page(doc, rng)
        issues = check_safe_zone(doc, page, Profile(ocr=ocr))
        preds = [(pymupdf.Rect(i.detail["bbox_pt"]), "cut" if i.severity.value == "error" else "margin")
                 for i in issues]
        used = set()
        for t in truth:
            k = stats[t["kind"]]
            hits = [j for j, (r, _) in enumerate(preds) if _overlap(r, t["rect"]) >= 0.3]
            used.update(hits)
            if t["status"] == "safe":
                k["safe"] += 1
                k["safe_flagged"] += int(bool(hits))
            else:
                k["at_risk"] += 1
                if hits:
                    k["found"] += 1
                    k["status_ok"] += int(any(preds[j][1] == t["status"] for j in hits))
        flags += len(preds)
        extra_flags += len([j for j in range(len(preds)) if j not in used])
    at_risk = sum(v["at_risk"] for v in stats.values())
    found = sum(v["found"] for v in stats.values())
    wrong = sum(v["safe_flagged"] for v in stats.values()) + extra_flags
    return {
        "ocr": ocr, "pages": pages, "seconds_per_page": round((time.time() - t0) / pages, 2),
        "recall": round(found / at_risk, 3) if at_risk else None,
        "precision": round((flags - wrong) / flags, 3) if flags else None,
        "status_correct": round(sum(v["status_ok"] for v in stats.values()) / found, 3) if found else None,
        "per_kind": {k: {"recall": round(v["found"] / v["at_risk"], 3) if v["at_risk"] else None,
                         "at_risk_items": v["at_risk"], "safe_items_flagged": v["safe_flagged"]}
                     for k, v in stats.items()},
        "flags": flags, "wrong_flags": wrong,
    }


def to_markdown(rows) -> str:
    out = ["| | Rules only | Rules + OCR |", "| --- | --- | --- |"]
    a, b = rows
    pct = lambda v: "n/a" if v is None else f"{v * 100:.0f}%"
    out.append(f"| At-risk items caught (recall) | {pct(a['recall'])} | {pct(b['recall'])} |")
    for k, name in (("text", "vector text"), ("image-text", "text inside images"), ("qr", "QR codes")):
        out.append(f"| &nbsp;&nbsp;{name} | {pct(a['per_kind'][k]['recall'])} | {pct(b['per_kind'][k]['recall'])} |")
    out.append(f"| Flags that are correct (precision) | {pct(a['precision'])} | {pct(b['precision'])} |")
    out.append(f"| Cut vs too-close labelled correctly | {pct(a['status_correct'])} | {pct(b['status_correct'])} |")
    out.append(f"| Time per page | {a['seconds_per_page']} s | {b['seconds_per_page']} s |")
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pages", type=int, default=60)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    rows = []
    for ocr in (False, True):
        print(f"Running {'with' if ocr else 'without'} OCR on {a.pages} pages...", flush=True)
        rows.append(evaluate(a.pages, a.seed, ocr))
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    md = to_markdown(rows)
    (out / "safezone.md").write_text(md)
    (out / "safezone.json").write_text(json.dumps(rows, indent=2))
    print(md)


if __name__ == "__main__":
    main()
