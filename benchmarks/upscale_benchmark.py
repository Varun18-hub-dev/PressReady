"""How well does AI upscaling recover a low-resolution photo, compared with ordinary resizing?

Standard super-resolution protocol: take the original photo, shrink it 4x, upscale it back, and compare
with the original on the luminance (Y) channel with a 4-pixel border removed. PSNR (dB, higher is better)
measures pixel fidelity; SSIM (0..1) measures structural similarity.

Two conditions:
  clean - the low-res image is a plain 4x downscale
  jpeg  - it is also saved as JPEG quality 75, as images placed in print PDFs often are

Test images are the standard Set5, Set14 and BSD100 sets (not included; get them with):
  git clone --depth 1 --filter=blob:none --sparse https://github.com/jbhuang0604/SelfExSR.git
  cd SelfExSR && git sparse-checkout set data/Set5/image_SRF_4 data/Set14/image_SRF_4 data/BSD100/image_SRF_4

    python benchmarks/upscale_benchmark.py --data SelfExSR/data [--pretrained realesr-general-x4v3.onnx]
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from pressready import upscale

SETS = ["Set5", "Set14", "BSD100"]


def y_channel(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float64) / 255
    return 16 + 65.481 * x[..., 0] + 128.553 * x[..., 1] + 24.966 * x[..., 2]


def score(sr: np.ndarray, hr: np.ndarray, shave: int = 4) -> tuple[float, float]:
    a, b = y_channel(sr)[shave:-shave, shave:-shave], y_channel(hr)[shave:-shave, shave:-shave]
    psnr = 10 * np.log10(255 ** 2 / np.mean((a - b) ** 2))
    return psnr, structural_similarity(a, b, data_range=255)


def onnx_upscaler(path: str):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def run(lr):
        y = sess.run(None, {"input": lr.astype(np.float32).transpose(2, 0, 1)[None] / 255})[0][0]
        return (np.clip(y, 0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing Set5/, Set14/, BSD100/")
    ap.add_argument("--pretrained", help="ONNX of the original Real-ESRGAN compact model, for comparison")
    ap.add_argument("--scale", type=int, default=4, choices=[2, 4])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    S = args.scale
    args.out = args.out or ("benchmarks/results/upscale" if S == 4 else f"benchmarks/results/upscale_x{S}")

    methods = {
        "Bicubic": lambda lr: cv2.resize(lr, (lr.shape[1] * S, lr.shape[0] * S), interpolation=cv2.INTER_CUBIC),
        "Lanczos": lambda lr: cv2.resize(lr, (lr.shape[1] * S, lr.shape[0] * S), interpolation=cv2.INTER_LANCZOS4),
    }
    if args.pretrained and S == 4:
        methods["Real-ESRGAN compact (original)"] = onnx_upscaler(args.pretrained)
    methods["PressReady (fine-tuned)"] = lambda lr: upscale.upscale(lr, scale=S)

    rows = []
    for cond in ["clean", "jpeg"]:
        for name in SETS:
            paths = sorted(glob.glob(f"{args.data}/{name}/image_SRF_4/*HR.png"))
            scores = {m: [] for m in methods}
            secs = {m: 0.0 for m in methods}
            for p in paths:
                hr = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
                h, w = hr.shape[0] // S * S, hr.shape[1] // S * S
                hr = hr[:h, :w]
                lr = cv2.resize(hr, (w // S, h // S), interpolation=cv2.INTER_AREA)
                if cond == "jpeg":
                    enc = cv2.imencode(".jpg", cv2.cvtColor(lr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
                    lr = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                for m, fn in methods.items():
                    t = time.perf_counter()
                    sr = fn(lr)
                    secs[m] += time.perf_counter() - t
                    scores[m].append(score(sr, hr))
            for m in methods:
                psnr, ssim = np.mean(scores[m], axis=0)
                rows.append({"condition": cond, "set": name, "images": len(paths), "method": m,
                             "psnr": round(float(psnr), 2), "ssim": round(float(ssim), 4),
                             "seconds_per_image": round(secs[m] / len(paths), 3)})
                print(f"{cond:5} {name:6} {m:32} PSNR {psnr:6.2f}  SSIM {ssim:.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    lines = []
    for cond in ["clean", "jpeg"]:
        lines += [f"\n**{cond}** (PSNR dB / SSIM)\n", "| Method | " + " | ".join(SETS) + " |",
                  "|---" * (len(SETS) + 1) + "|"]
        for m in methods:
            cells = [next(f"{r['psnr']:.2f} / {r['ssim']:.3f}" for r in rows
                          if r["condition"] == cond and r["set"] == s and r["method"] == m) for s in SETS]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
