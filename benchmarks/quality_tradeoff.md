# Measure quality and runtime trade-offs under JPEG compression

Image-weighted means across Set5, Set14 and BSD100 show a smaller advantage over bicubic after JPEG compression at both scales. The 4x clean gain rounds to 1.31 dB when differencing saved set means before rounding. Subtracting the displayed 27.48 and 26.16 yields 1.32. Per-image uncertainty cannot be recovered from set means.

Run `python benchmarks/quality_tradeoff.py` from the repository root with Python 3.9+ to replay committed data offline.

```text
2x clean vs Bicubic | PSNR +1.76 dB | SSIM +0.0298 | extra +1.255 s/image
2x clean vs Lanczos | PSNR +1.65 dB | SSIM +0.0277 | extra +1.253 s/image
2x jpeg vs Bicubic | PSNR +1.03 dB | SSIM +0.0215 | extra +1.231 s/image
2x jpeg vs Lanczos | PSNR +1.06 dB | SSIM +0.0232 | extra +1.230 s/image
4x clean vs Bicubic | PSNR +1.31 dB | SSIM +0.0521 | extra +0.348 s/image
4x clean vs Lanczos | PSNR +1.27 dB | SSIM +0.0503 | extra +0.347 s/image
4x jpeg vs Bicubic | PSNR +0.79 dB | SSIM +0.0335 | extra +0.329 s/image
4x jpeg vs Lanczos | PSNR +0.81 dB | SSIM +0.0352 | extra +0.328 s/image
```
