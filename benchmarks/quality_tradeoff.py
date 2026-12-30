"""Rebuild image-weighted quality and timing comparisons from saved set means."""
import json
from pathlib import Path

SETS = {"Set5": 5, "Set14": 14, "BSD100": 100}


def aggregate(rows, method, condition):
    group = [r for r in rows if r["method"] == method and r["condition"] == condition]
    if len(group) != len(SETS) or {r["set"]: r["images"] for r in group} != SETS:
        raise ValueError(f"Check image counts and duplicate sets for {method} {condition}")
    return tuple(sum(r["images"] * r[key] for r in group) / sum(SETS.values())
                 for key in ("psnr", "ssim", "seconds_per_image"))


def report():
    for scale, filename in [(2, "upscale_x2.json"), (4, "upscale.json")]:
        rows = json.loads((Path(__file__).parent / "results" / filename).read_text())
        for condition in ("clean", "jpeg"):
            model = aggregate(rows, "PressReady (fine-tuned)", condition)
            for baseline in ("Bicubic", "Lanczos"):
                ref = aggregate(rows, baseline, condition)
                print(f"{scale}x {condition} vs {baseline} | PSNR {model[0]-ref[0]:+.2f} dB "
                      f"| SSIM {model[1]-ref[1]:+.4f} | extra {model[2]-ref[2]:+.3f} s/image")


if __name__ == "__main__":
    report()
