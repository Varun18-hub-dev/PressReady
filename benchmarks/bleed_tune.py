"""Tune Stable Diffusion bleed settings on a DEV set, kept apart from the test photos in bleed_benchmark.py.

Dev set: DIV2K validation photos 1-24, shrunk 4x (about 510x350, similar to the BSD100 test photos).
Each setting rebuilds a 16 px border; the best mean PSNR wins. Needs a CUDA GPU.

    python benchmarks/bleed_tune.py --div2k DIV2K_valid_HR
"""
import argparse, glob, itertools, time

import cv2
import numpy as np

from pressready import bleed

ap = argparse.ArgumentParser()
ap.add_argument("--div2k", required=True)
ap.add_argument("--n", type=int, default=24)
args = ap.parse_args()
assert bleed.ai_available(), "needs a CUDA GPU and diffusers"
B = 16

imgs = []
for p in sorted(glob.glob(f"{args.div2k}/*.png"))[:args.n]:
    img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    imgs.append(cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA))


def border_psnr(a, b):
    m = np.ones(a.shape[:2], bool); m[B:-B, B:-B] = False
    d = a.astype(float)[m] - b.astype(float)[m]
    return 10 * np.log10(255 ** 2 / np.mean(d ** 2))


def score(fn):
    t = time.time()
    v = [border_psnr(fn(np.ascontiguousarray(i[B:-B, B:-B])), i) for i in imgs]
    return float(np.mean(v)), (time.time() - t) / len(imgs)


base, _ = score(lambda x: cv2.copyMakeBorder(x, B, B, B, B, cv2.BORDER_REPLICATE))
print(f"dev set: {len(imgs)} images   stretch baseline {base:.2f} dB", flush=True)
results = []
for strength, prompt in itertools.product([0.2, 0.35, 0.5, 0.7, 1.0], [None, ""]):
    ps, sec = score(lambda x: bleed.extend(x, B, strength=strength, prompt=prompt))
    name = "default prompt" if prompt is None else "empty prompt"
    results.append((ps, strength, name))
    print(f"strength {strength:4.2f}  {name:15}  {ps:.2f} dB  ({ps - base:+.2f} vs stretch)  {sec:.1f} s/img", flush=True)
best = max(results)
print(f"\nBEST: strength {best[1]}  {best[2]}  {best[0]:.2f} dB ({best[0] - base:+.2f} vs stretch)", flush=True)
