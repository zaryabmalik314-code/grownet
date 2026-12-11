"""Train a GrowNet brain on the graphics card (PyTorch) and save it in the format grownet.exe reads.

    python tools/train_gpu.py targets/lgu.png brains/lgu.bin --size 64 --rounds 12000

The network is exactly the one in src/automaton.h (Perception -> Dense -> ReLU -> Dense), so the
C++ program loads the result and runs it. Method: Growing Neural Cellular Automata, Distill 2020.
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("picture"); p.add_argument("brain")
p.add_argument("--size", type=int, default=64)      # picture is shrunk to this many cells
p.add_argument("--pad", type=int, default=8)        # empty cells around it
p.add_argument("--hidden", type=int, default=128)
p.add_argument("--rounds", type=int, default=12000)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--pool", type=int, default=1024)
p.add_argument("--lr", type=float, default=2e-3)
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
C, H = 16, a.hidden

# ---- target: RGBA, colours multiplied by alpha, centred on the grid ----
img = Image.open(a.picture).convert("RGBA")
img.thumbnail((a.size, a.size), Image.LANCZOS)
rgba = np.asarray(img, dtype=np.float32) / 255.0
rgba[..., :3] *= rgba[..., 3:]
gh, gw = rgba.shape[0] + 2 * a.pad, rgba.shape[1] + 2 * a.pad
target = np.zeros((gh, gw, 4), np.float32)
target[a.pad:a.pad + rgba.shape[0], a.pad:a.pad + rgba.shape[1]] = rgba
target = torch.tensor(target).permute(2, 0, 1).to(dev)            # 4 x h x w

# ---- the automaton ----
ident = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8.0
kernels = torch.stack([ident, sx, sx.T]).to(dev)                   # same order as Perception in layer.h
kernels = kernels[:, None].repeat_interleave(C, 0)                 # 3C x 1 x 3 x 3, grouped by filter

w1 = torch.empty(H, 3 * C, device=dev); torch.nn.init.xavier_uniform_(w1)
b1 = torch.zeros(H, device=dev)
w2 = torch.zeros(C, H, device=dev)                                 # starts at zero: "do nothing"
b2 = torch.zeros(C, device=dev)
params = [w1, b1, w2, b2]
for q in params: q.requires_grad_(True)

def alive(x):
    return F.max_pool2d(x[:, 3:4], 3, 1, 1) > 0.1

def step(x):
    pre = alive(x)
    y = torch.cat([F.conv2d(x, kernels[i * C:(i + 1) * C], padding=1, groups=C) for i in range(3)], 1)
    y = F.relu(F.conv2d(y, w1[:, :, None, None], b1))
    dx = F.conv2d(y, w2[:, :, None, None], b2)
    fire = (torch.rand(x.shape[0], 1, gh, gw, device=dev) < 0.5)
    x = x + dx * (fire & pre)
    return x * (pre & alive(x))

def seed(n):
    x = torch.zeros(n, C, gh, gw, device=dev)
    x[:, 3:, gh // 2, gw // 2] = 1.0
    return x

def loss_of(x):
    return ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))

yy, xx = torch.meshgrid(torch.arange(gh, device=dev), torch.arange(gw, device=dev), indexing="ij")
def damage(x):
    n = x.shape[0]
    r = torch.empty(n, 1, 1, device=dev).uniform_(0.1, 0.4) * gw / 2
    cx = gw / 2 + torch.empty(n, 1, 1, device=dev).uniform_(-0.5, 0.5) * gw / 2
    cy = gh / 2 + torch.empty(n, 1, 1, device=dev).uniform_(-0.5, 0.5) * gh / 2
    keep = ((xx - cx) ** 2 + (yy - cy) ** 2 > r * r).float()
    return x * keep[:, None]

def save_brain(path):
    with open(path, "wb") as f:
        f.write(f"GROWNET1 {gw} {gh} {C} {H}\n".encode())
        for q in params: f.write(q.detach().cpu().numpy().astype("<f4").tobytes())

def save_preview(x, path):
    rgb = (1 - x[:, 3:4].clamp(0, 1) + x[:, :3]).clamp(0, 1)
    t = (1 - target[3:4] + target[:3])[None]
    row = torch.cat([t, rgb], 0).permute(0, 2, 3, 1).cpu().numpy()
    Image.fromarray((np.concatenate(list(row), 1) * 255).astype(np.uint8)).resize((row.shape[2] * len(row) * 3, gh * 3), Image.NEAREST).save(path)

opt = torch.optim.Adam(params, lr=a.lr)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(a.rounds * 0.5), int(a.rounds * 0.85)], 0.2)
pool = seed(a.pool)
os.makedirs("out", exist_ok=True)
print(f"{dev}: grid {gw} x {gh}, hidden {H}, {a.rounds} rounds", flush=True)
start = time.time(); avg = None
for it in range(1, a.rounds + 1):
    idx = torch.randperm(a.pool, device=dev)[:a.batch]
    x = pool[idx]
    with torch.no_grad():
        order = loss_of(x).argsort(descending=True)
        idx, x = idx[order], x[order]
        x[:1] = seed(1)                       # worst one starts again from a seed
        x[-3:] = damage(x[-3:])               # best three get a hole punched in them
    try:
        for _ in range(int(np.random.randint(64, 97))): x = step(x)
        loss = loss_of(x).mean()
        opt.zero_grad(); loss.backward()
    except torch.OutOfMemoryError:            # graphics card is full: use a smaller batch and carry on
        del x; torch.cuda.empty_cache()
        a.batch = max(3, a.batch - 1)
        print("out of GPU memory, batch is now", a.batch, flush=True)
        continue
    with torch.no_grad():
        for q in params: q.grad /= q.grad.norm() + 1e-8
    opt.step(); sched.step()
    pool[idx] = x.detach()
    avg = loss.item() if avg is None else 0.98 * avg + 0.02 * loss.item()
    if it % 50 == 0:
        el = time.time() - start
        print(f"round {it} / {a.rounds}  loss {loss.item():.5f}  avg {avg:.5f}  {(a.rounds - it) * el / it / 60:.0f} min left", flush=True)
    if it % 500 == 0 or it == a.rounds:
        save_brain(a.brain); save_preview(x.detach(), "out/gpu_preview.png")
print("Saved", a.brain, flush=True)
