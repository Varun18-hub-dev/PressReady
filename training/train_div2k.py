"""GPU training of Real-ESRGAN compact (x4 fine-tune, or x2 with SCALE=2) for fidelity (L1) on DIV2K train; model selection on DIV2K valid;
test on Set5/Set14/BSD100. Used on a RunPod L40S (~1 h). Run from /workspace with DIV2K_train_HR/, DIV2K_valid_HR/,
SelfExSR/ and realesr-general-x4v3.pth next to it:  python PressReady/training/train_div2k.py
"""
import glob, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor

import cv2, numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from srvgg import SRVGGNetCompact

SCALE = int(os.environ.get("SCALE", "4"))
STEPS, BATCH, P, MAX_MIN = 30000, 32, 128 // SCALE * 2, 55   # P = low-res patch; stops after MAX_MIN min
W = os.environ.get("WORKDIR", "/workspace")
OUT = f"{W}/ft_best.pth" if SCALE == 4 else f"{W}/ft_best_x{SCALE}.pth"
dev = "cuda"; torch.backends.cudnn.benchmark = True
random.seed(0); np.random.seed(0); torch.manual_seed(0)
rd = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

print("loading DIV2K into RAM...", flush=True)
with ThreadPoolExecutor(16) as ex:
    train = list(ex.map(rd, sorted(glob.glob(f"{W}/DIV2K_train_HR/*.png"))))
    val = list(ex.map(rd, sorted(glob.glob(f"{W}/DIV2K_valid_HR/*.png"))[:20]))
print(f"train {len(train)}  val {len(val)}", flush=True)
assert len(train) == 800 and len(val) == 20, "DIV2K not extracted where expected"


def degrade(hr, jpeg=None):
    h, w = hr.shape[0] // SCALE * SCALE, hr.shape[1] // SCALE * SCALE
    hr = hr[:h, :w]
    lr = cv2.resize(hr, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA)
    if jpeg:
        enc = cv2.imencode(".jpg", cv2.cvtColor(lr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1]
        lr = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return lr, hr


class Patches(torch.utils.data.Dataset):
    def __len__(self):
        return 10 ** 9

    def __getitem__(self, i):
        r = random.Random(i)
        img = train[r.randrange(len(train))]
        S = P * SCALE
        y, x = r.randrange(img.shape[0] - S), r.randrange(img.shape[1] - S)
        hr = img[y:y + S, x:x + S]
        if r.random() < .5: hr = hr[:, ::-1]
        if r.random() < .5: hr = hr[::-1]
        if r.random() < .5: hr = hr.transpose(1, 0, 2)
        lr, hr = degrade(np.ascontiguousarray(hr), r.randint(60, 95) if r.random() < .5 else None)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255
        return t(lr), t(hr)


def y_psnr(sr, hr, sh=4):
    w = torch.tensor([65.481, 128.553, 24.966], device=sr.device).view(1, 3, 1, 1)
    a, b = (sr * w).sum(1)[..., sh:-sh, sh:-sh], (hr * w).sum(1)[..., sh:-sh, sh:-sh]
    return 10 * torch.log10(255 ** 2 / ((a - b) ** 2).mean()).item()


@torch.no_grad()
def evaluate(m, imgs, jpeg=None, crop=None):
    m.eval(); out = []
    for img in imgs:
        if crop: img = img[:crop, :crop]
        lr, hr = degrade(img, jpeg)
        t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().to(dev) / 255
        out.append(y_psnr(m(t(lr)).clamp(0, 1), t(hr)))
    m.train()
    return float(np.mean(out))


m = SRVGGNetCompact(upscale=SCALE).to(dev)
sd = torch.load(f"{W}/realesr-general-x4v3.pth", map_location=dev, weights_only=True)
sd = sd.get("params", sd)
if SCALE != 4:  # reuse every layer except the last one, whose output channels depend on the scale
    last = max(int(k.split(".")[1]) for k in sd if k.startswith("body.") and sd[k].dim() == 4)
    sd = {k: v for k, v in sd.items() if not k.startswith(f"body.{last}.")}
print("loaded", m.load_state_dict(sd, strict=False), flush=True)
opt = torch.optim.Adam(m.parameters(), lr=2e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-6)
val_score = lambda: (evaluate(m, val, None, 768) + evaluate(m, val, 75, 768)) / 2
best = val_score()
torch.save(m.state_dict(), OUT)
print(f"start  val PSNR {best:.2f} dB (pretrained)", flush=True)
dl = iter(torch.utils.data.DataLoader(Patches(), batch_size=BATCH, num_workers=12, persistent_workers=True))
t0 = time.time(); run = 0.0
for it in range(1, STEPS + 1):
    x, y = (a.to(dev, non_blocking=True) for a in next(dl))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(x)
    loss = F.l1_loss(out.float(), y)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    run += loss.item()
    el = (time.time() - t0) / 60
    if it % 200 == 0:
        print(f"step {it}/{STEPS}  L1 {run / 200:.4f}  {el:.1f} min  eta {el / it * (STEPS - it):.0f} min", flush=True)
        run = 0.0
    if it % 2000 == 0 or it == STEPS or el > MAX_MIN:
        v = val_score(); tag = ""
        if v > best:
            best = v; torch.save(m.state_dict(), OUT); tag = "  <- best, saved"
        print(f"          val PSNR {v:.2f} dB{tag}", flush=True)
    if el > MAX_MIN:
        print("time budget reached, stopping", flush=True)
        break

m.load_state_dict(torch.load(OUT, weights_only=True))
print(f"\nTEST x{SCALE} (never used for training or selection)   clean / JPEG q75   [bicubic]", flush=True)
for s in ["Set5", "Set14", "BSD100"]:
    imgs = [rd(p) for p in sorted(glob.glob(f"{W}/SelfExSR/data/{s}/image_SRF_4/*HR.png"))]
    bic = []
    for q in (None, 75):
        v = []
        for img in imgs:
            lr, hr = degrade(img, q)
            up = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)
            t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().to(dev) / 255
            v.append(y_psnr(t(up), t(hr)))
        bic.append(np.mean(v))
    print(f"{s:7} n={len(imgs):3}   {evaluate(m, imgs):.2f} / {evaluate(m, imgs, 75):.2f} dB   "
          f"[{bic[0]:.2f} / {bic[1]:.2f}]", flush=True)
print(f"done -> {OUT}", flush=True)
