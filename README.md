# PressReady

**Preflight print PDFs before they reach the press.** PressReady checks a PDF for the problems that make a print shop hold a job (missing bleed, low-resolution or RGB images, non-embedded fonts, too much ink, text or QR codes that will be cut off) and writes a visual report. It can also **fix low-resolution images with fine-tuned AI upscaling models** and add missing bleed with tuned Stable Diffusion. The pixel analysis runs in a small C++ engine exposed to Python with pybind11.

![PressReady web UI checking a job with prepress errors](docs/web-ui.png)

## What it checks

| Check | What goes wrong on press | How PressReady measures it |
|---|---|---|
| **Bleed** | White slivers at the trimmed edge | Distance from `TrimBox` to `BleedBox` (or `MediaBox`) on all four sides |
| **Image resolution** | Blurry, pixelated photos | *Effective* dpi: pixel size ÷ placed size, taken from the image's transform matrix, so scaled and rotated images are measured correctly. `--fix` upscales them with AI |
| **Image color space** | Colors shift when RGB is converted to CMYK at the RIP | Color space of every placed image |
| **Font embedding** | The press substitutes a different font, so text reflows | Every font on every page; Type 3 is skipped because its glyphs are drawn in the PDF itself |
| **Total ink coverage (TAC)** | Ink doesn't dry, sheets set off and stick | Page rendered to a CMYK raster; C++ sums C+M+Y+K per pixel and compares it to the press limit (default 300%) |
| **Safe zone** | The guillotine is ±1 mm accurate, so a phone number or QR code near the trim gets cut | Text from the PDF text layer, **text inside images found with OCR**, and QR codes found with OpenCV; each is measured against the trim line and the safe margin (default 3 mm) |

Each finding is an **error** (hold the job) or a **warning** (operator should look). Thresholds come from a `Profile`, so a newspaper press (TAC 240%) and a coated sheet-fed press (TAC 300–340%) are both one flag away.

## Quick start

```bash
pip install .[ai,ocr]                 # builds the C++ extension with CMake + pybind11; ai/ocr add the models
python examples/make_samples.py       # writes a clean job and a broken job
pressready examples/bad_job.pdf --html report.html --json report.json
pressready examples/bad_job.pdf --fix fixed.pdf     # AI-upscale low-res images, then re-check
```

```
ERROR p1   fonts             Font 'Helvetica' is not embedded; the press will substitute another font.
ERROR p1   image-resolution  Image at 38 dpi effective (minimum 150).
ERROR p1   ink-coverage      Ink coverage reaches 400% (limit 300%) on 35.3% of the page.
ERROR p2   bleed             Bleed is 1.0 mm; press needs 3.0 mm.
ERROR p2   safe-zone         Text inside an image “CALL 080 4455 6677” crosses the trim line by 1.0 mm and will be cut.
WARN  p1   bleed             No TrimBox: the finished size is undefined, so bleed cannot be verified.
WARN  p1   image-colorspace  RGB image: it will be converted to CMYK at print time and colors may shift.
WARN  p1   image-colorspace  RGB image: it will be converted to CMYK at print time and colors may shift.
WARN  p1   image-resolution  Image at 169 dpi effective (recommended 300).
WARN  p2   image-colorspace  RGB image: it will be converted to CMYK at print time and colors may shift.
WARN  p2   image-colorspace  RGB image: it will be converted to CMYK at print time and colors may shift.
WARN  p2   safe-zone         Text “www.example-shop.com  |  Offer valid till 31 Dec” is 1.7 mm from the trim (keep it 3 mm inside).
WARN  p2   safe-zone         QR code is 1.2 mm from the trim (keep it 3 mm inside).
FAIL: bad_job.pdf — 5 error(s), 8 warning(s) [2 page(s), engine c++]
```

### Web UI

```bash
pip install .[web]
pressready-web                        # open http://127.0.0.1:8000
```

Drop a PDF onto the page, or click **Try a broken job** or **Try a print-ready job**. The UI shows every finding with its measured values. Click a finding to jump to its page, where you can switch between three views: the page, an **ink-coverage heatmap**, and a **screened preview**. The press-condition sliders (ink limit, bleed, resolution) re-run the check as you move them, so you can see how the same file passes on one press and fails on another. The page and its API (`POST /api/preflight`, `GET /api/health`) are served by FastAPI. Uploads are limited to 50 MB and checked for a PDF header.

### Command line

The exit code is `0` pass, `1` warnings, `2` errors, `3` unreadable. A hot folder or CI job can route files on that alone.

```bash
pressready job.pdf --tac-limit 240 --bleed-mm 5 --min-dpi 250   # a different press condition
```

From Python:

```python
from pressready import preflight, Profile
report = preflight("job.pdf", Profile(tac_limit_pct=320))
print(report.status, [i.message for i in report.errors])
```

## How it works

```
PDF ──► PyMuPDF ──┬─► document structure ──► bleed · images · fonts checks ──┐
                  ├─► text layer + image crops ──► OCR · QR ──► safe zone ──┤
                  │                                                        ├─► Report ─► terminal · JSON · HTML · web UI
                  └─► CMYK raster (H×W×4) ──► C++ inkcore ──► TAC stats ───┘
                                                   └──► Floyd–Steinberg screening ──► preview
```

* **`cpp/inkcore.cpp`** has two kernels. `tac_analyze` makes one pass over the raster for the per-pixel ink map, max, mean and over-limit count. `halftone_fs` does serpentine Floyd–Steinberg error diffusion per separation, which is the step where a RIP turns continuous tone into printable dots. Both take NumPy arrays without copying and release the GIL.
* **`src/pressready/ink.py`** loads the C++ module and keeps NumPy and pure-Python reference versions of both kernels. The tests check that C++ matches them exactly.
* **`src/pressready/bleed.py`** adds missing bleed (Stable Diffusion on a GPU, edge stretch otherwise).
* **`src/pressready/upscale.py`** runs the upscaling model in tiles and replaces low-res images in the PDF.
* **`src/pressready/safezone.py`** finds text (text layer + OCR on images) and QR codes and measures each against the trim.
* **`src/pressready/checks.py`** holds the checks, the `Profile` thresholds and the `Report` model.
* **`src/pressready/web.py`** + **`static/index.html`** make up the web UI: a FastAPI backend and one dependency-free page.
* **`src/pressready/report.py`** renders JSON and one self-contained HTML page with three views per page: the page, the ink heatmap, and the screened preview.

### Safe-zone check (OCR)

Most preflight tools only see live text. In real jobs a lot of text is baked into images: a banner with a phone number, a logo with a slogan, a scanned flyer. PressReady renders each placed image, runs OCR on it ([RapidOCR](https://github.com/RapidAI/RapidOCR): DBNet detection + CRNN recognition, ONNX models, fully offline, CPU only), merges words into lines and maps each box back to page coordinates. QR codes are found with OpenCV on the full page and on each image crop. Every item is then labelled **safe**, **too close** (warning) or **will be cut** (error), and outlined on the page preview.

OCR is optional: `pip install pressready[ocr]`. Without it the check still covers live text and QR codes, and the report says that text inside images wasn't checked. `--no-ocr` turns it off, and `--safe-margin-mm` changes the margin.

**Evaluation.** `benchmarks/safezone_benchmark.py` generates pages with known ground truth: A4 with 3 mm bleed, text-free distractor photos, and 5–7 items each (live text, text inside images, QR codes) placed safe, 0.8–2 mm from the trim, or 1–2.5 mm past it. Results on 60 held-out pages (seed 2026, 237 at-risk items):

| | Rules only | Rules + OCR |
|---|---|---|
| At-risk items caught (recall) | 60% | **99%** |
| &nbsp;&nbsp;vector text | 100% | 100% |
| &nbsp;&nbsp;text inside images | 1% | **98%** |
| &nbsp;&nbsp;QR codes | 100% | 100% |
| Flags that are correct (precision) | 99% | 100% |
| Cut vs too-close labelled correctly | 99% | 97% |
| Time per page (2-core CPU) | 0.41 s | 3.45 s |

How I got there, honestly: the first run on the test seed gave 78% recall with OCR. I then debugged only on a separate dev seed (7): OCR missed text touching the image edge and dropped short words at the ends of lines, so crops are now padded and lines are extended along their ink. The test seed was run again after those fixes, and once more after clamping OCR boxes to their image (padding had let them spill past it), which only changed the cut/too-close labelling (93% → 97%). Remaining weak spot: OCR boxes are a little looser than the true text, so text 0.8–1 mm from the trim is sometimes measured as just past it. The pages are synthetic (printed fonts, clean backgrounds), so real artwork with script fonts or busy photos will do worse.

### AI upscaling for low-resolution images

`pressready job.pdf --fix fixed.pdf` (or the **AI-fix** button in the web UI) replaces every image placed below the recommended resolution with an upscaled version and re-checks the file. Images that need at most 2× go through a 2× model, the rest through a 4× model, and the result is resized down if it overshoots 300 dpi. On the broken sample the 38 dpi image (an error) becomes 152 dpi, and the 169 dpi image reaches 300 dpi.

The models are Real-ESRGAN's compact network (SRVGGNetCompact, 1.2 M parameters, run with ONNX Runtime on CPU, in overlapping tiles). **The pretrained model failed my test.** It's trained with a GAN loss to make images *look* sharp, so it invents texture and over-saturates colour, and it scored **below plain bicubic resizing**. For print that's the wrong goal, because the press must reproduce the customer's photo. So I retrained it for fidelity (L1 loss):

* **4×:** fine-tuned from the Real-ESRGAN weights on **DIV2K** (800 training photos), half the inputs JPEG-compressed like images in real PDFs. Model selection on 20 DIV2K validation photos. 30,000 steps, batch 32, on one L40S GPU (~26 min).
* **2×:** same recipe, every layer reused except the last (whose shape depends on the scale); the best checkpoint after ~50 minutes (sharing the GPU with the bleed benchmark).
* The first version was trained on a CPU on 90 Urban100 images (`training/finetune_sr.py`); DIV2K (`training/train_div2k.py`) added +0.27 dB on average.

![Low-res input, bicubic, original Real-ESRGAN, fine-tuned model, original photo](docs/upscale-compare.png)

**Evaluation** (`benchmarks/upscale_benchmark.py`): standard super-resolution protocol on Set5, Set14 and BSD100, 119 images never used for training or model selection. PSNR in dB on the luminance channel, higher is better.

**4×**

| | Set5 | Set14 | BSD100 | All 119, clean | All 119, JPEG q75 input |
|---|---|---|---|---|---|
| Bicubic resize | 28.64 | 26.21 | 26.03 | 26.16 dB / SSIM 0.704 | 25.55 dB / SSIM 0.651 |
| Lanczos resize | 28.79 | 26.28 | 26.07 | 26.21 / 0.706 | 25.54 / 0.649 |
| Real-ESRGAN compact, original | 26.70 | 25.18 | 25.44 | 25.46 / 0.698 | 24.64 / 0.650 |
| **PressReady 4×** | **31.53** | **28.14** | **27.18** | **27.48 / 0.756** | **26.35 / 0.684** |

**2×**

| | Set5 | Set14 | BSD100 | All 119, clean | All 119, JPEG q75 input |
|---|---|---|---|---|---|
| Bicubic resize | 34.16 | 30.72 | 29.85 | 30.13 dB / SSIM 0.874 | 28.94 dB / SSIM 0.821 |
| Lanczos resize | 34.47 | 30.88 | 29.94 | 30.24 / 0.876 | 28.91 / 0.819 |
| **PressReady 2×** | **37.08** | **32.81** | **31.50** | **31.89 / 0.904** | **29.97 / 0.842** |

That's **+1.32 dB over bicubic at 4× and +1.76 dB at 2×** (Set5: +2.9 dB for both), and +2.0 dB over the 4× model I started from. On CPU it takes about 0.35 s per image at 4× and 1.25 s at 2× (the 2× input has 4× more pixels). Full per-set tables are in `benchmarks/results/`.

Limits: 4× is the most it can add, so a 38 dpi image reaches 152 dpi, which clears the hard minimum but not the 300 dpi recommendation. CMYK images and images with transparency are skipped rather than round-tripped through RGB. Weights: BSD-3 licence from Real-ESRGAN, see `src/pressready/models/`.

### AI bleed with Stable Diffusion

A PDF exported without bleed ends exactly at the trim, so a cut that's off by a fraction of a millimetre leaves a white sliver. `--fix` adds the missing bleed: it renders the page in CMYK, stretches the edge pixels outward as a first guess, lets **Stable Diffusion inpainting** (`stable-diffusion-v1-5/stable-diffusion-inpainting`, fp16, Hugging Face diffusers) refine that strip in 512 px windows walking around the page, and builds a new page with the strip underneath and the original vector page on top, TrimBox and BleedBox set. Nothing inside the trim changes. Flat-colour edges are filled directly, and pages whose artwork stops short of the edge just get white bleed. CMYK colours never leave CMYK: Stable Diffusion paints the C/M/Y planes and the K plane separately. The generated strip is tagged so the other checks, OCR and upscaling ignore it. It needs a CUDA GPU (`pip install pressready[bleed]`); without one it falls back to the stretched edge and says so.

**Evaluation** (`benchmarks/bleed_benchmark.py`, L40S GPU): cut a 16 px border (3 mm at ~135 dpi) off 114 real photos (BSD100 + Set14), rebuild it, and compare with the real border. PSNR of the rebuilt border, higher is better:

| Method | Mean PSNR | Better than stretch on | Better than mirror on | Time / image |
|---|---|---|---|---|
| Mirror | 17.53 dB | | | instant |
| Stretch edge pixels | 19.20 dB | | | instant |
| Stable Diffusion, as-is (paints from noise) | 13.78 dB | 5% of images | 23% of images | 3.4 s |
| **Stable Diffusion, tuned (shipped)** | **19.83 dB** | **89%** | **99%** | 1.9 s |
| Stable Diffusion, tuned + fine-tuned | 19.85 dB | 90% | 100% | 1.9 s |

![Real border vs stretch, mirror and Stable Diffusion](docs/bleed-compare.png)

Top-left corners of three test photos, the white box marking where the trim was; everything outside it was rebuilt. Stretching leaves streaks (left edge, top row), mirroring doubles the clouds (middle row), Stable Diffusion continues the scene. Picture from the fine-tuned run; the shipped tuned version scores within 0.02 dB of it.

**How it got there.** Used as-is, Stable Diffusion *invented* content at the edge (a blue object in a sky, a white pole, a blue stripe on a yellow background; [picture](docs/bleed-compare-untuned.png)) and lost clearly to stretching. The fix was to stop it painting from noise: it now starts from the stretched edge and may change it only partly (`strength`), and every window runs at the 512 px SD was trained at. Strength was chosen on a separate dev set (24 DIV2K validation photos, `benchmarks/bleed_tune.py`): from 3.5 dB below stretch at strength 1.0 to 0.69 dB above it at 0.7. I then fine-tuned the UNet for 45 minutes on DIV2K with thin edge masks and an empty prompt (`training/finetune_sd_bleed.py`); it gained only 0.02 dB more on the test photos, not worth shipping a 1.7 GB model, so PressReady uses the tuned stock model. The test photos were used once per final version, never for choosing settings.

Limits: the gain over stretching is real but modest (+0.63 dB), most of the bleed is cut off anyway, and it needs a GPU. On a CPU-only machine the stretched edge is what you get.

### Performance

On a 2-core Xeon @ 2.1 GHz, measured with `python benchmarks/bench_ink.py`:

| Kernel | Input | C++ | Reference | Speed-up |
|---|---|---|---|---|
| TAC analysis | A4 @ 150 dpi, CMYK (1240×1754×4) | 3.3 ms | NumPy 18.2 ms | 5.5× |
| Halftone (4 separations) | A4 @ 150 dpi | 77 ms | — | — |
| Halftone | 256×256×4 | 2.3 ms | Python 122 ms | 53× |

NumPy is already vectorized, so C++ wins on TAC by doing everything in one pass with no temporary arrays. Error diffusion can't be vectorized because each pixel depends on the error from its neighbours, so that's where native code matters most.

## Tests

```bash
pip install .[test] && pytest -q
```

There are 40 tests. They check that the C++ kernels match the references (bit-exact for halftoning), that halftoning preserves tone, and that each check catches its problem in the generated sample jobs, including exact effective-dpi values, that the safe-zone check finds text inside images only when OCR is on, and that the AI fix removes the resolution error, leaves CMYK images alone, keeps flat colours flat and has no seams between tiles, and that the bleed fix clears bleed errors without touching the artwork inside the trim. They also cover profile thresholds, report rendering, CLI exit codes, and the web API (uploads, samples, settings, rejecting bad input). CI builds the extension and runs everything on Ubuntu and Windows with Python 3.11 and 3.12.

## Limitations

* **Ink coverage depends on the RGB→CMYK conversion.** Native CMYK content is measured as-is. RGB content goes through MuPDF's default conversion, not the press's ICC output profile, so its TAC is an estimate.
* **The screened preview uses error diffusion (FM screening).** Offset presses mostly use AM halftone dots at a screen angle. The preview shows the idea, not the exact dot shape.
* **Not checked yet:** spot colors and separations, overprint, transparency flattening, hairline rules, PDF/X conformance.

## Roadmap

- ICC-managed conversion (LittleCMS) so ink coverage matches a real press profile
- Spot-color and overprint checks
- AM screening at configurable angle and frequency
- Process pages in parallel (the kernels already release the GIL)

## License

MIT
