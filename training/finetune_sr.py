"""Fine-tune Real-ESRGAN compact (x4) for fidelity (L1) on Urban100; validate on held-out Urban100 images.

Test sets (Set5/Set14/BSD100) are never touched here. Ran on a 2-core CPU, ~1 s/step, ~55 min.

    # data: git sparse-checkout of jbhuang0604/SelfExSR with data/Urban100/image_SRF_4 (see benchmarks/upscale_benchmark.py)
    # weights: https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
    python training/finetune_sr.py 3000 SelfExSR/data realesr-general-x4v3.pth
    python training/export_onnx.py ft_best.pth src/pressready/models/pressready-sr-x4.onnx
"""
import glob, random, time, sys
import cv2, numpy as np, torch, torch.nn.functional as F
from srvgg import SRVGGNetCompact

torch.set_num_threads(2)
random.seed(0); np.random.seed(0); torch.manual_seed(0)
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
DATA = sys.argv[2] if len(sys.argv) > 2 else 'SelfExSR/data'
WEIGHTS = sys.argv[3] if len(sys.argv) > 3 else 'realesr-general-x4v3.pth'
BATCH, LR_PATCH, SCALE = 16, 40, 4

paths = sorted(glob.glob(f'{DATA}/Urban100/image_SRF_4/*HR.png'))
train_p, val_p = paths[:90], paths[90:]
load = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
train = [load(p) for p in train_p]
val = [load(p) for p in val_p]


def degrade(hr):
    h, w = hr.shape[0] // SCALE * SCALE, hr.shape[1] // SCALE * SCALE
    hr = hr[:h, :w]
    lr = cv2.resize(hr, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA)
    if random.random() < 0.5:                       # images placed in PDFs are often JPEGs
        q = random.randint(60, 95)
        lr = cv2.imdecode(cv2.imencode('.jpg', lr, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return lr, hr


def batch():
    xs, ys = [], []
    P = LR_PATCH * SCALE
    for _ in range(BATCH):
        img = random.choice(train)
        y0, x0 = random.randint(0, img.shape[0] - P), random.randint(0, img.shape[1] - P)
        hr = img[y0:y0 + P, x0:x0 + P]
        if random.random() < 0.5: hr = hr[:, ::-1]
        if random.random() < 0.5: hr = hr[::-1]
        if random.random() < 0.5: hr = hr.transpose(1, 0, 2)
        lr, hr = degrade(np.ascontiguousarray(hr))
        xs.append(lr); ys.append(hr)
    t = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float() / 255
    return t(xs), t(ys)


def y_psnr(sr, hr, sh=4):
    w = torch.tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    a, b = (sr * w).sum(1)[..., sh:-sh, sh:-sh], (hr * w).sum(1)[..., sh:-sh, sh:-sh]
    return 10 * torch.log10(255 ** 2 / ((a - b) ** 2).mean()).item()


@torch.no_grad()
def validate(m):
    m.eval(); out = []
    rng = random.getstate(); random.seed(123)
    for img in val:
        img = img[:384, :384]                      # keep validation quick on CPU
        lr, hr = degrade(img)
        t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255
        out.append(y_psnr(m(t(lr)).clamp(0, 1), t(hr)))
    random.setstate(rng); m.train()
    return float(np.mean(out))


m = SRVGGNetCompact()
sd = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
m.load_state_dict(sd.get('params', sd))
opt = torch.optim.Adam(m.parameters(), lr=2e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS, eta_min=1e-6)
best = validate(m)
print(f'start  val PSNR {best:.2f} dB (pretrained)', flush=True)
torch.save(m.state_dict(), 'ft_best.pth')
t0 = time.time(); run = 0.0
for it in range(1, ITERS + 1):
    x, y = batch()
    loss = F.l1_loss(m(x), y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    run += loss.item()
    if it % 50 == 0:
        el = time.time() - t0
        print(f'iter {it}/{ITERS}  L1 {run / 50:.4f}  {el / it:.2f}s/it  eta {el / it * (ITERS - it) / 60:.0f} min', flush=True)
        run = 0.0
    if it % 250 == 0 or it == ITERS:
        v = validate(m)
        tag = ''
        if v > best:
            best = v; torch.save(m.state_dict(), 'ft_best.pth'); tag = '  <- best, saved'
        print(f'          val PSNR {v:.2f} dB{tag}', flush=True)
print(f'done, best val PSNR {best:.2f} dB', flush=True)
