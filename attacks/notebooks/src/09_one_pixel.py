# %% [markdown]
# # Attacks 09 · The one-pixel attack (Su et al. 2019), and whether it works on a face crop
#
# **The paper.** J. Su, D. V. Vargas, K. Sakurai, "One Pixel Attack for Fooling Deep Neural Networks", IEEE Transactions on Evolutionary Computation 2019 ([arXiv 1710.08864](https://arxiv.org/abs/1710.08864)).
# Change **one** pixel, to any colour, at any place. No gradient is needed: **differential evolution** (a population of candidate (x, y, r, g, b) changes, mixed and selected by the model's own output) finds the pixel.
# On 32 × 32 CIFAR-10 images it fooled the tested networks on roughly 70% of the images (untargeted), with the model's scores alone (black box).
#
# **Why it matters here.** Attacks 01-08 spread a tiny change over every pixel. This is the opposite budget: a huge change on as few pixels as possible. Does it threaten a deepfake detector that looks at 380 × 380 face crops?
#
# | section | question |
# |---|---|
# | 0 | Data and a small CIFAR-10 network trained here |
# | 1 | Differential evolution: 1, 3 and 5 pixels on CIFAR-10 |
# | 2 | Controls: the same number of pixels set at random |
# | 3 | The same attack on the DFDC winner (380 × 380 face crops) |
# | 4 | Lessons |
#
# **Data rules.** CIFAR-10 images are shown; FF++ face crops are not (numbers only).

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
EPOCHS = 4 if QUICK else 15
N_ATTACK = 30 if QUICK else 200          # CIFAR test images attacked
POP, ITERS = (100, 30) if QUICK else (400, 100)   # differential evolution (the paper: 400, 100)
N_FACES = 2 if QUICK else 12             # B7 fake crops attacked
POP_F, ITERS_F = (30, 5) if QUICK else (60, 20)    # far below the paper's 400 x 100: B7 costs ~1,000x a CIFAR net

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from IPython.display import display

from pvd import config as C, dfdc as D, viz
C.seed_everything()
OUT = C.OUTPUTS / "attacks09"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()
CIFAR = C.ROOT / "data/cifar10/cifar-10-batches-bin"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# %% [markdown]
# ## 0 · CIFAR-10 and a small network
#
# The binary release (no pickle): 50,000 training and 10,000 test images, 32 × 32, ten classes.
# The network is a small all-convolutional net in the spirit of the paper's: 6 convolutions with batch norm, global average pooling. It is trained here with light augmentation (random crop, flip); a checkpoint is written after every epoch and a rerun resumes from it.
#
# | column | meaning |
# |---|---|
# | image | 32 × 32 × 3, integers 0..255 |
# | label | class 0-9 |

# %%
def read(f):
    a = np.fromfile(f, np.uint8).reshape(-1, 3073)
    return a[:, 1:].reshape(-1, 3, 32, 32), a[:, 0].astype(int)


Xtr, ytr = map(np.concatenate, zip(*[read(CIFAR / f"data_batch_{i}.bin") for i in range(1, 6)]))
Xte, yte = read(CIFAR / "test_batch.bin")
print(f"train {Xtr.shape}, test {Xte.shape}; classes: {np.bincount(ytr)}")

# %% [markdown]
# **What it looks like.** Two test images per class, at their real 32 × 32 size, enlarged without smoothing: one pixel is one visible square.

# %%
fig, axs = plt.subplots(2, 10, figsize=(15, 3.4))
for c in range(10):
    for r, i in enumerate(np.flatnonzero(yte == c)[:2]):
        axs[r, c].imshow(Xte[i].transpose(1, 2, 0), interpolation="nearest"); axs[r, c].axis("off")
    axs[0, c].set_title(CLASSES[c], fontsize=9)
plt.suptitle("CIFAR-10 test images, 32 × 32", fontsize=10); plt.tight_layout(); plt.savefig(OUT / "cifar_examples.png", dpi=110); plt.show()


def net():
    def blk(i, o, s=1):
        return [nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*blk(3, 64), *blk(64, 64), *blk(64, 128, 2), *blk(128, 128), *blk(128, 256, 2), *blk(256, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))


MEAN = torch.tensor([125.3, 123.0, 113.9], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([63.0, 62.1, 66.7], device=DEV).view(1, 3, 1, 1)
model = net().to(DEV)
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=EPOCHS * (len(Xtr) // 256 + 1))
CK = OUT / f"cifar_net_latest_e{EPOCHS}.pt"
start = 0
if CK.exists():
    ck = torch.load(CK, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); start = ck["epoch"]
    torch.set_rng_state(ck["rng"]); print(f"resumed at epoch {start} of {EPOCHS}")
Xtr_t = torch.from_numpy(Xtr).float(); ytr_t = torch.from_numpy(ytr)
for ep in range(start, EPOCHS):
    model.train(); perm = torch.randperm(len(Xtr_t)); tot = 0.0
    for i in range(0, len(perm), 256):
        j = perm[i:i + 256]
        xb = Xtr_t[j].to(DEV)
        xb = torch.where(torch.rand(len(j), 1, 1, 1, device=DEV) < 0.5, xb.flip(-1), xb)
        pad = torch.nn.functional.pad(xb, (4, 4, 4, 4), mode="reflect"); dx, dy = np.random.randint(0, 9, 2)
        xb = pad[..., dy:dy + 32, dx:dx + 32]
        loss = nn.functional.cross_entropy(model((xb - MEAN) / STD), ytr_t[j].to(DEV))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(j)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1,
                "rng": torch.get_rng_state()}, CK)
    print(f"epoch {ep + 1}: train loss {tot / len(Xtr_t):.3f}", flush=True)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)


def probs(x_uint8_like):
    with torch.no_grad():
        return torch.softmax(model((x_uint8_like.float() - MEAN) / STD), 1)


Xte_t = torch.from_numpy(Xte).to(DEV)
pred = torch.cat([probs(Xte_t[i:i + 1000]).argmax(1) for i in range(0, len(Xte_t), 1000)]).cpu().numpy()
print(f"test accuracy {(pred == yte).mean():.3f}")

# %% [markdown]
# ## 1 · Differential evolution, 1 / 3 / 5 pixels
#
# A candidate is d pixels, each (x, y, r, g, b). Each generation, every candidate i gets a challenger a + 0.5 (b − c) from three others (the paper's DE/rand/1, F = 0.5, no crossover); the challenger replaces i if it lowers the probability of the true class more.
# Stop early as soon as one candidate makes the true class lose the top place. Only test images the network classifies correctly are attacked.

# %%
def apply(img, cand, d):
    """img (3,H,W) uint8 tensor; cand (P, 5d) floats -> (P,3,H,W) images with the pixels set."""
    H, W = img.shape[1:]
    out = img.unsqueeze(0).repeat(len(cand), 1, 1, 1).clone()
    c = cand.view(len(cand), d, 5)
    xs, ys = c[..., 0].round().long().clamp(0, W - 1), c[..., 1].round().long().clamp(0, H - 1)
    rgb = c[..., 2:].round().clamp(0, 255).to(out.dtype)
    pidx = torch.arange(len(cand), device=img.device)[:, None].expand(-1, d)
    for ch in range(3):
        out[pidx, ch, ys, xs] = rgb[..., ch]
    return out


def de_attack(img, label, d, score_fn, pop=POP, iters=ITERS, seed=0):
    """Untargeted: minimise P(true class). Returns (success, final P(true), best candidate, generations used)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    H, W = img.shape[1:]
    lo = torch.tensor([0, 0, 0, 0, 0] * d, dtype=torch.float32); hi = torch.tensor([W - 1, H - 1, 255, 255, 255] * d, dtype=torch.float32)
    popu = (lo + torch.rand(pop, 5 * d, generator=g) * (hi - lo)).to(img.device)
    lo, hi = lo.to(img.device), hi.to(img.device)

    def fitness(c):
        p = score_fn(apply(img, c, d))
        return p[:, label], p.argmax(1) != label

    f, ok = fitness(popu)
    for it in range(iters):
        if ok.any():
            i = int(torch.nonzero(ok)[0])
            return True, float(f[i]), popu[i], it
        r = torch.stack([torch.randperm(pop, generator=g)[:3] for _ in range(pop)]).to(img.device)
        chal = (popu[r[:, 0]] + 0.5 * (popu[r[:, 1]] - popu[r[:, 2]])).clamp(lo, hi)
        fc, okc = fitness(chal)
        better = fc < f
        popu[better], f[better], ok[better] = chal[better], fc[better], okc[better]
    if ok.any():                       # a success in the last generation counts (review L7: argmin of P(true) can miss it)
        i = int(torch.nonzero(ok)[0])
        return True, float(f[i]), popu[i], iters
    i = int(f.argmin())
    return False, float(f[i]), popu[i], iters


ok_idx = np.flatnonzero(pred == yte)
rng = np.random.default_rng(0)
attack_idx = rng.choice(ok_idx, N_ATTACK, replace=False)
rows, examples = [], []
for d in [1, 3, 5]:
    for n, i in enumerate(attack_idx):
        img = Xte_t[i]
        succ, p_true, cand, gens = de_attack(img, int(yte[i]), d, probs, seed=n)
        newp = probs(apply(img, cand[None], d))[0]
        rows.append({"pixels": d, "image": int(i), "success": succ, "P(true) after": p_true, "generations": gens,
                     "new class": CLASSES[int(newp.argmax())]})
        if d == 1 and succ and len(examples) < 6:
            examples.append((i, cand))
res = pd.DataFrame(rows)
tab = res.groupby("pixels").agg(images=("success", "size"), success_rate=("success", "mean"), median_P_true=("P(true) after", "median")).reset_index()
display(tab.round(3))

# %%
if examples:
    fig, ax = plt.subplots(2, len(examples), figsize=(2.2 * len(examples), 4.6))
    for k, (i, cand) in enumerate(examples):
        img = Xte_t[i]; adv = apply(img, cand[None], 1)[0]
        a0, a1 = (ax[0, k], ax[1, k]) if len(examples) > 1 else (ax[0], ax[1])
        a0.imshow(img.permute(1, 2, 0).cpu().numpy()); a0.set_title(f"{CLASSES[yte[i]]} ({probs(img[None])[0, yte[i]]:.0%})", fontsize=8)
        p = probs(adv[None])[0]; j = int(p.argmax())
        a1.imshow(adv.permute(1, 2, 0).cpu().numpy()); a1.set_title(f"-> {CLASSES[j]} ({p[j]:.0%})", fontsize=8)
        x, y = cand[0].round().int().item(), cand[1].round().int().item()
        a1.add_patch(plt.Circle((x, y), 2.5, fill=False, color="yellow", lw=1.2))
        a0.axis("off"); a1.axis("off")
    plt.suptitle("One pixel changed (yellow circle)", fontsize=10); plt.tight_layout(); plt.savefig(OUT / "examples.png", dpi=130); plt.show()

# %% [markdown]
# ## 2 · Control: the same number of pixels at random
#
# For every attacked image: 400 random candidates (random places, random colours), the best of them kept. If random pixels fooled the network as often, the search would be doing nothing.
# 400 random tries are 100 times fewer queries than the evolution may spend (POP x (ITERS + 1) = 40,400), so a second column gives random search the same budget (review M4, 2026-11-22).

# %%
N_EQ = POP * (ITERS + 1)
crow = []
for d in [1, 3, 5]:
    for n, i in enumerate(attack_idx):
        img = Xte_t[i]
        g = torch.Generator().manual_seed(1000 + n)
        cand = (torch.rand(400, 5 * d, generator=g) * torch.tensor([31, 31, 255, 255, 255] * d)).to(DEV)
        p = probs(apply(img, cand, d))
        hit400 = bool((p.argmax(1) != int(yte[i])).any())
        hit_eq = hit400
        for c0 in range(400, N_EQ, 4000):                 # the same 400 first, then more draws up to the evolution's budget
            if hit_eq:
                break
            m = min(4000, N_EQ - c0)
            cand = (torch.rand(m, 5 * d, generator=g) * torch.tensor([31, 31, 255, 255, 255] * d)).to(DEV)
            hit_eq = bool((probs(apply(img, cand, d)).argmax(1) != int(yte[i])).any())
        crow.append({"pixels": d, "fooled by best of 400 random": hit400, f"fooled by best of {N_EQ:,} random (equal effort)": hit_eq})
ctrl = pd.DataFrame(crow).groupby("pixels").mean().reset_index()
display(ctrl.round(3))

# %% [markdown]
# ## 3 · The same attack on the DFDC winner
#
# The DFDC winner sees 380 × 380 face crops: 144,400 pixels, against 1,024 on CIFAR. One pixel is 0.0007% of the crop.
# Attacked: fake crops the winner scores above 0.5; success = the score drops below 0.5. The search is smaller than on CIFAR (B7 is about 1,000 times more expensive to run): population and generations as in the settings cell.
#
# The diagram draws both to scale: the same single red pixel on a CIFAR image and on a face crop (a grey canvas stands in for the face: no FF++ faces are shown).

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [32, 380]})
for ax, n in zip(axs, [32, 380]):
    canvas = np.full((n, n, 3), 0.8); canvas[n // 2, n // 2] = [1, 0, 0]
    ax.imshow(canvas, interpolation="nearest"); ax.set_xticks([0, n - 1]); ax.set_yticks([0, n - 1])
    ax.set_title(f"{n} × {n}\none pixel = {100 / n ** 2:.4f}%", fontsize=9)
axs[1].add_patch(plt.Circle((190, 190), 12, fill=False, color="red", lw=1))
plt.suptitle("The same one-pixel budget, drawn to scale (red circle marks the pixel on the crop)", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "pixel_scale.png", dpi=110); plt.show()

# %%
model_b7 = D.load_winner()
for p in model_b7.parameters():
    p.requires_grad_(False)
BM = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1) * 255
BS = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1) * 255


def b7_probs(x, batch=20):
    with torch.no_grad():
        pf = torch.cat([torch.sigmoid(model_b7((x[i:i + batch].float() - BM) / BS)[:, 0]) for i in range(0, len(x), batch)])
    return torch.stack([1 - pf, pf], 1)                    # classes: 0 real, 1 fake


ff = D.ffpp_rows("c23", 30)
crops = []
for r in ff[ff.method == "Deepfakes"].itertuples():
    for c in D.cached_faces(r.name, r.path, n_frames=16)["crops"][::8][:2]:
        crops.append(c)
Xf = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(DEV)
pf0 = b7_probs(Xf)[:, 1].cpu().numpy()
caught = np.flatnonzero(pf0 > 0.5)[:N_FACES]
frows = []
for d in [1, 5]:
    for n, i in enumerate(caught):
        succ, p_fake, _, gens = de_attack(Xf[i], 1, d, b7_probs, pop=POP_F, iters=ITERS_F, seed=n)
        frows.append({"pixels": d, "success": succ, "P(fake) before": float(pf0[i]), "P(fake) after": p_fake})
fres = pd.DataFrame(frows)
ftab = fres.groupby("pixels").agg(crops=("success", "size"), success_rate=("success", "mean"), median_P_fake_before=("P(fake) before", "median"),
                                  median_P_fake_after=("P(fake) after", "median")).reset_index()
display(ftab.round(3))

# %% [markdown]
# ## 4 · Lessons
#
# Full run 2026-11-22 (50 min on MPS): a small CNN trained here for 15 epochs (CIFAR-10 test accuracy 0.899), 200 correctly classified test images, differential evolution with the paper's population 400 and 100 generations. One seed. The cell below prints the numbers.
#
# 1. **One pixel fools the network on 25.5% of the images; 3 pixels on 58.5%, 5 on 63.5%.** (Third full run, 2026-11-22 after the review's L7 and M4 changes: 25.5 / 58.5 / 63.5%; the runs before gave 59.0 and 63.0 at 3 and 5 pixels, one image each way, which is MPS run-to-run noise.) The paper reports about 70% for one pixel on its CIFAR networks (AllConv, NiN, VGG16). Our network and training differ, so the gap is not a failed reproduction; I have not tested which difference causes it.
# 2. **The search beats random at the same cost, but not by much at one pixel.** Random changes of the same size, best of 400: 15.0%, 26.0% and 30.5%. Best of 40,400, the evolution's own budget (400 x 101 generations): 23.0%, 39.5% and 49.0%. So at 1 pixel the evolution (25.5%) is barely ahead of random search with the same queries; at 3 and 5 pixels it is ahead by 19 and 14.5 points. Most of the one-pixel 'attack' is the budget, not the search.
# 3. **On a 380 × 380 face crop it does nothing.** The DFDC winner (EfficientNet-B7) keeps all 12 fake crops above 0.5 at 1 and at 5 pixels; the median P(fake) moves from 0.988 to 0.986 (1 pixel) and 0.985 (5 pixels). One pixel is 1/1,024 of a CIFAR image and 1/144,400 of a face crop.
# 4. **Caveat:** on B7 the search is much smaller than on CIFAR (population 60, 20 generations, because B7 costs about 1,000 times more per evaluation). A full-size search might do better; the near-zero movement of the median suggests not by much (HYPOTHESIS).
# 5. **The lesson for detectors:** the threat at full resolution is the spread-out change of attacks 01-08 (every pixel by 1-4 grey levels), not a few loud pixels.

# %%
print(f"CIFAR test accuracy {(pred == yte).mean():.3f}")
print(tab.round(3).to_string(index=False))
print(ctrl.round(3).to_string(index=False))
print(ftab.round(3).to_string(index=False))
