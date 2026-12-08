"""Command line: `pressready job.pdf --html report.html`.

Exit codes follow hot-folder conventions so a print workflow can route jobs:
0 = pass, 1 = warnings (operator review), 2 = errors (hold the job), 3 = could not read file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import report as render
from .checks import Profile, Severity, preflight

_COLORS = {Severity.ERROR: "\033[31m", Severity.WARN: "\033[33m", Severity.INFO: "\033[36m"}


def build_parser() -> argparse.ArgumentParser:
    d = Profile()
    p = argparse.ArgumentParser(prog="pressready", description="Preflight a PDF for print.")
    p.add_argument("pdf", type=Path)
    p.add_argument("--json", type=Path, help="write the report as JSON")
    p.add_argument("--html", type=Path, help="write a visual HTML report")
    p.add_argument("--bleed-mm", type=float, default=d.bleed_mm)
    p.add_argument("--min-dpi", type=float, default=d.min_dpi_warn, help="recommended image resolution")
    p.add_argument("--error-dpi", type=float, default=d.min_dpi_error, help="hard minimum image resolution")
    p.add_argument("--tac-limit", type=float, default=d.tac_limit_pct, help="max total ink, percent")
    p.add_argument("--raster-dpi", type=int, default=d.raster_dpi, help="resolution for ink analysis")
    p.add_argument("--safe-margin-mm", type=float, default=d.safe_margin_mm,
                   help="keep text and QR codes this far inside the trim")
    p.add_argument("--no-ocr", action="store_true", help="skip looking for text inside images")
    p.add_argument("--fix", type=Path, metavar="OUT.pdf",
                   help="fix low-res images (AI upscaling) and missing bleed (Stable Diffusion), save here, then check it")
    p.add_argument("--no-color", action="store_true")
    return p


def _fix(src: Path, out: Path, profile: Profile) -> None:
    import pymupdf

    from . import bleed, upscale

    doc = pymupdf.open(src)
    for f in upscale.fix_low_res(doc, below_dpi=profile.min_dpi_warn, target_dpi=profile.min_dpi_warn):
        what = f"skipped ({f.skipped})" if f.skipped else f"{f.dpi_before} → {f.dpi_after} dpi " \
            f"({f.pixels_before[0]}×{f.pixels_before[1]} → {f.pixels_after[0]}×{f.pixels_after[1]} px)"
        print(f"FIX   p{f.page:<3} image-resolution  AI upscale: {what}")
    doc, fixes = bleed.fix_bleed(doc, bleed_mm=profile.bleed_mm)
    for f in fixes:
        print(f"FIX   p{f.page:<3} bleed             {f.bleed_before_mm:.1f} → {f.bleed_after_mm:.1f} mm ({f.method})")
    doc.save(out, garbage=3, deflate=True)
    print(f"Saved {out}; checking the fixed file:\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile = Profile(bleed_mm=args.bleed_mm, min_dpi_warn=args.min_dpi, min_dpi_error=args.error_dpi,
                      tac_limit_pct=args.tac_limit, raster_dpi=args.raster_dpi,
                      safe_margin_mm=args.safe_margin_mm, ocr=not args.no_ocr)
    if args.fix:
        try:
            _fix(args.pdf, args.fix, profile)
        except Exception as exc:
            print(f"pressready: cannot fix {args.pdf}: {exc}", file=sys.stderr)
            return 3
        args.pdf = args.fix
    try:
        rep = preflight(args.pdf, profile)
    except Exception as exc:  # unreadable or not a PDF
        print(f"pressready: cannot read {args.pdf}: {exc}", file=sys.stderr)
        return 3

    color = sys.stdout.isatty() and not args.no_color
    for issue in rep.issues:
        tag = issue.severity.value.upper().ljust(5)
        if color:
            tag = f"{_COLORS[issue.severity]}{tag}\033[0m"
        where = f"p{issue.page}" if issue.page else "doc"
        print(f"{tag} {where:<4} {issue.check:<17} {issue.message}")
    print(f"{rep.status}: {rep.file} — {len(rep.errors)} error(s), {len(rep.warnings)} warning(s) "
          f"[{rep.pages} page(s), engine {rep.backend}]")

    if args.json:
        args.json.write_text(render.to_json(rep), encoding="utf-8")
    if args.html:
        args.html.write_text(render.to_html(rep), encoding="utf-8")
    return {"PASS": 0, "WARN": 1, "FAIL": 2}[rep.status]


if __name__ == "__main__":
    sys.exit(main())
