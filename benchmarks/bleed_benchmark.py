"""How well does AI bleed rebuild the artwork past the trim, compared with the classic tricks?

Protocol: take a real photo, cut a B-pixel border off every side (the photo inside is "the page, trimmed"),
rebuild the border with each method, and compare it with the real border that was cut off (PSNR in dB
over the border pixels only, all three colour channels; higher is better).

  stretch - repeat the outermost row/column of pixels outward (the usual automatic bleed)
  mirror  - reflect the artwork at the edge
  AI      - PressReady's Stable Diffusion inpainting, run exactly as in a PDF fix (512 px windows walking
            around the edge). Needs a CUDA GPU.

B = 16 px is 3 mm at ~135 dpi, close to the 150 dpi PressReady renders at.
Images: BSD100 + Set14 (see upscale_benchmark.py for how to get them).

    python benchmarks/bleed_benchmark.py --data SelfExSR/data
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np

from pressready import bleed


def border_psnr(a: np.ndarray, b: np.ndarray, B: int) -> float:
    mask = np.ones(a.shape[:2], bool)
    mask[B:-B, B:-B] = False
    d = a.astype(np.float64)[mask] - b.astype(np.float64)[mask]
    return float(10 * np.log10(255 ** 2 / np.mean(d ** 2)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--border", type=int, default=16)
    ap.add_argument("--out", default="benchmarks/results/bleed")
    args = ap.parse_args()
    B = args.border
    if not bleed.ai_available():
        raise SystemExit("Stable Diffusion needs a CUDA GPU and diffusers (pip install pressready[bleed]).")

    paths = sorted(glob.glob(f"{args.data}/BSD100/image_SRF_4/*HR.png") +
                   glob.glob(f"{args.data}/Set14/image_SRF_4/*HR.png"))
    methods = {
        "Stretch edge pixels": lambda x: cv2.copyMakeBorder(x, B, B, B, B, cv2.BORDER_REPLICATE),
        "Mirror": lambda x: cv2.copyMakeBorder(x, B, B, B, B, cv2.BORDER_REFLECT),
        "PressReady AI (Stable Diffusion)": lambda x: bleed.extend(x, B, use_ai=True),
    }
    scores = {m: [] for m in methods}
    examples = []
    secs = {m: 0.0 for m in methods}
    for i, p in enumerate(paths):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        inner = np.ascontiguousarray(img[B:-B, B:-B])
        for m, fn in methods.items():
            t = time.perf_counter()
            out = fn(inner)
            secs[m] += time.perf_counter() - t
            scores[m].append(border_psnr(out, img, B))
        if i in (3, 17, 42):   # a few fixed examples for the README picture
            examples.append([img] + [fn(inner) for fn in methods.values()])
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(paths)} images", flush=True)

    ai = np.array(scores["PressReady AI (Stable Diffusion)"])
    rows = [{"method": m, "images": len(paths), "border_px": B,
             "psnr_mean": round(float(np.mean(v)), 2), "psnr_median": round(float(np.median(v)), 2),
             "ai_better_on": round(float((ai > np.array(v)).mean() * 100), 1) if m != "PressReady AI (Stable Diffusion)" else None,
             "seconds_per_image": round(secs[m] / len(paths), 3)} for m, v in scores.items()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    lines = [f"Border {B} px, {len(paths)} images (BSD100 + Set14). PSNR over the rebuilt border, dB.\n",
             "| Method | Mean PSNR | Median | AI better on | Time / image |", "|---|---|---|---|---|"]
    for r in rows:
        better = f"{r['ai_better_on']:.0f}% of images" if r["ai_better_on"] is not None else "-"
        lines.append(f"| {r['method']} | {r['psnr_mean']:.2f} | {r['psnr_median']:.2f} | {better} | {r['seconds_per_image']:.2f} s |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _example_picture(examples, list(methods), B, out.parent.parent.parent / "docs" / "bleed-compare.png")


def _example_picture(examples, names, B, path):
    """Top-left corner of each example: the real border vs each rebuilt one (border outlined)."""
    rows = []
    for ex in examples:
        tiles = []
        for img in ex:
            t = cv2.resize(img[:96, :96], (240, 240), interpolation=cv2.INTER_NEAREST)
            k = 240 // 96
            cv2.rectangle(t, (B * k, B * k), (239, 239), (255, 255, 255), 1)
            tiles += [t, np.full((240, 6, 3), 255, np.uint8)]
        rows += [np.hstack(tiles[:-1]), np.full((6, 4 * 240 + 3 * 6, 3), 255, np.uint8)]
    head = np.full((30, 4 * 240 + 3 * 6, 3), 255, np.uint8)
    for j, n in enumerate(["Real (what was cut off)"] + names):
        cv2.putText(head, n, (j * 246 + 6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack([head] + rows[:-1]), cv2.COLOR_RGB2BGR))
    print(f"example picture -> {path}")


if __name__ == "__main__":
    main()
