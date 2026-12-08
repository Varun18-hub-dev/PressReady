"""Fine-tune Stable Diffusion 1.5 inpainting for print bleed: continue the edge, don't invent.

Training data: random 512x512 crops of DIV2K train photos (downscaled 2-4x first so a crop holds a
scene, not a texture). Each crop gets a mask covering a thin strip (8-48 px) along 1-4 of its edges,
which is exactly the shape of a bleed strip. Prompt is always empty, so the model learns plain
continuation. Standard latent-diffusion inpainting objective (predict the added noise), UNet only;
VAE and text encoder stay frozen.

Model selection: border PSNR on DIV2K validation photos 1-24 (same dev set as bleed_tune.py),
checked every 250 steps with the pipeline PressReady uses. Test photos are never touched.

    python training/finetune_sd_bleed.py --div2k-train DIV2K_train_HR --div2k-valid DIV2K_valid_HR \
        --out sd_bleed_unet --minutes 45
Then: PRESSREADY_SD_UNET=sd_bleed_unet python benchmarks/bleed_benchmark.py ...
"""
import argparse, copy, glob, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor

import cv2, numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--div2k-train", required=True)
ap.add_argument("--div2k-valid", required=True)
ap.add_argument("--out", default="sd_bleed_unet")
ap.add_argument("--minutes", type=float, default=45)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--eval-every", type=int, default=250)
args = ap.parse_args()

from diffusers import AutoPipelineForInpainting, DDPMScheduler
from pressready import bleed

dev = "cuda"
random.seed(0); np.random.seed(0); torch.manual_seed(0)
MODEL = bleed.SD_MODEL
pipe = AutoPipelineForInpainting.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16",
                                                 safety_checker=None, requires_safety_checker=False).to(dev)
pipe.set_progress_bar_config(disable=True)
unet = copy.deepcopy(pipe.unet).float()       # trainable fp32 copy (bf16 autocast); pipe keeps an fp16 one
unet.enable_gradient_checkpointing()
bleed._pipe = lambda: pipe                     # evaluations run PressReady's own bleed code on this pipeline
vae, text_encoder, tokenizer = pipe.vae, pipe.text_encoder, pipe.tokenizer
noise_sched = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler")
with torch.no_grad():
    ids = tokenizer([""], padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt").input_ids
    empty = text_encoder(ids.to(dev))[0].float()

print("loading DIV2K train...", flush=True)
rd = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
with ThreadPoolExecutor(16) as ex:
    train = list(ex.map(rd, sorted(glob.glob(f"{args.div2k_train}/*.png"))))
print(f"train {len(train)} photos", flush=True)


def sample():
    img = random.choice(train)
    hi = min(4.0, min(img.shape[:2]) / 512)          # never shrink below a 512 px crop
    f = random.uniform(min(2.0, hi), hi)
    img = cv2.resize(img, (int(img.shape[1] / f), int(img.shape[0] / f)), interpolation=cv2.INTER_AREA)
    y, x = random.randrange(img.shape[0] - 512 + 1), random.randrange(img.shape[1] - 512 + 1)
    crop = img[y:y + 512, x:x + 512]
    if random.random() < .5: crop = crop[:, ::-1]
    mask = np.zeros((512, 512), np.float32)
    for side in random.sample(range(4), random.randint(1, 4)):
        w = random.randint(8, 48)
        if side == 0: mask[:w] = 1
        elif side == 1: mask[-w:] = 1
        elif side == 2: mask[:, :w] = 1
        else: mask[:, -w:] = 1
    return np.ascontiguousarray(crop), mask


def batch(n):
    imgs, masks = zip(*[sample() for _ in range(n)])
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1
    m = torch.from_numpy(np.stack(masks))[:, None].to(dev)
    return x, m


# Dev evaluation: the real PressReady path (stretched first guess, strength, 512 windows).
B = 16
dev_imgs = []
for p in sorted(glob.glob(f"{args.div2k_valid}/*.png"))[:24]:
    im = rd(p)
    dev_imgs.append(cv2.resize(im, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv2.INTER_AREA))


def border_psnr(a, b):
    m = np.ones(a.shape[:2], bool); m[B:-B, B:-B] = False
    d = a.astype(float)[m] - b.astype(float)[m]
    return 10 * np.log10(255 ** 2 / np.mean(d ** 2))


@torch.no_grad()
def evaluate():
    pipe.unet.load_state_dict(unet.state_dict())          # copy current weights into the fp16 pipeline
    v = [border_psnr(bleed.extend(np.ascontiguousarray(i[B:-B, B:-B]), B, prompt=""), i) for i in dev_imgs]
    return float(np.mean(v))


stretch = float(np.mean([border_psnr(cv2.copyMakeBorder(np.ascontiguousarray(i[B:-B, B:-B]), B, B, B, B,
                                                        cv2.BORDER_REPLICATE), i) for i in dev_imgs]))
best = evaluate()
print(f"dev: stretch {stretch:.2f} dB | SD before fine-tune {best:.2f} dB (strength {bleed.SD_STRENGTH})", flush=True)
pipe.unet.save_pretrained(args.out)

opt = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=1e-2)
t0 = time.time(); step = 0; run = 0.0
unet.train()
while (time.time() - t0) / 60 < args.minutes:
    step += 1
    x, m = batch(args.batch)
    with torch.no_grad():
        lat = vae.encode(x.half()).latent_dist.sample().float() * vae.config.scaling_factor
        masked = vae.encode((x * (1 - m)).half()).latent_dist.sample().float() * vae.config.scaling_factor
        m64 = F.interpolate(m, size=lat.shape[-2:], mode="nearest")
    noise = torch.randn_like(lat)
    t = torch.randint(0, noise_sched.config.num_train_timesteps, (lat.shape[0],), device=dev)
    noisy = noise_sched.add_noise(lat, noise, t)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = unet(torch.cat([noisy, m64, masked], 1), t, empty.expand(lat.shape[0], -1, -1)).sample
    loss = F.mse_loss(pred.float(), noise)
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0); opt.step()
    run += loss.item()
    el = (time.time() - t0) / 60
    if step % 50 == 0:
        print(f"step {step}  loss {run / 50:.4f}  {el:.1f}/{args.minutes:.0f} min", flush=True); run = 0.0
    if step % args.eval_every == 0:
        v = evaluate(); tag = ""
        if v > best:
            best = v; pipe.unet.save_pretrained(args.out); tag = "  <- best, saved"
        print(f"          dev border PSNR {v:.2f} dB (stretch {stretch:.2f}){tag}", flush=True)
v = evaluate()
if v > best:
    best = v; pipe.unet.save_pretrained(args.out)
print(f"done: best dev {best:.2f} dB vs stretch {stretch:.2f} dB -> {args.out}", flush=True)
