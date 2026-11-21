# %% [markdown]
# # Attacks 02 · Reproducing Carlini & Farid (2020): evading a fake-image detector
#
# **The paper.** N. Carlini and H. Farid, "Evading Deepfake-Image Detectors with White- and Black-Box Attacks", CVPR Workshops 2020 ([arXiv 2004.00622](https://arxiv.org/abs/2004.00622)).
# They attacked the detector of Wang et al. (CVPR 2020): a ResNet-50 trained on ProGAN images with blur and JPEG augmentation, which generalised to other GANs.
# No official code was released; the attacks below are written from the paper's description.
#
# **The problem.** A detector that is public can be attacked with its own gradient. Attacks 01 showed that a change of 1 grey level flips two of our detectors.
# This notebook asks the same question on the detector the paper used, with the paper's budgets, and checks whether its numbers hold on our data.
#
# | section | paper's attack | paper's number (ProGAN, 224 px) |
# |---|---|---|
# | 0 | the data and the detector | clean AUC 0.966 |
# | 1 | lowest-bit flips on as few pixels as possible (L0) | 1% of pixels fools 50% of fakes; 2%: 71.3%; 4%: 89.7%; under 11%: nearly all |
# | 2 | lowest-bit flips wherever they help (all pixels allowed) | AUC 0.966 to 0.0005 (abstract) |
# | 3 | one universal 24 × 24 patch (1% of the image) for every fake | AUC 0.966 to 0.085 |
# | 4 | black box: attack a home-made surrogate, send the result to the real detector | surrogate 0.85 to 0.003; Wang 0.96 to 0.22 |
# | 5 | controls: random flips, JPEG re-save | (not in the paper) |
# | 6 | lessons | |
#
# **What differs from the paper.** Our fakes are BigGAN images from Tiny GenImage (128 px), not ProGAN; BigGAN is one of the GANs in Wang et al.'s test set.
# Real and fake images go through the same steps (centre crop, resize to 128 px, up to 224 px, JPEG q96), so file format, size and resizing history give nothing away.
# Without the 128 px step the BigGAN fakes (128 px) are upscaled and blurry while the real photos are downscaled and sharp: Wang et al.'s detector hardly cares (AUC 0.963 vs 0.948 with the same history, 100 + 100 images), but a detector trained on our data could learn "blurry = fake".
# The paper's surrogate was trained on 2 million images; ours is trained on about 4,000 (section 4).
# **Data rules.** Only generated (fake) images are shown. The real photos are ImageNet pictures and are never displayed.

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_TEST = 60 if QUICK else 200          # test fakes and test reals each (BigGAN folder)
N_PATCH_TRAIN = 200 if QUICK else 1000 # fakes the universal patch is optimised on (disjoint from the test fakes)
PATCH_STEPS = 150 if QUICK else 600
SUR_EPOCHS = 3 if QUICK else 12        # surrogate ResNet-18, trained from scratch
FPR = 0.05                             # the paper's threshold: 5% of clean reals called fake

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from IPython.display import display
from PIL import Image
from sklearn.metrics import roc_auc_score

from pvd import config as C, images as I, viz
C.seed_everything()
OUT = C.OUTPUTS / "attacks02"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()
WEIGHTS = C.ROOT / "data/weights/cnndetection"

# %% [markdown]
# ## 0 · The data and the detector
#
# One row per image of the Tiny GenImage BigGAN folder. The real images in that folder are ImageNet photos; the fakes are BigGAN samples of the same classes.
#
# | column | meaning |
# |---|---|
# | path | the image file |
# | generator | BigGAN (the folder) |
# | split | train / val as shipped |
# | label | 1 = generated, 0 = real photo |
#
# The detector is Wang et al.'s released checkpoint `blur_jpg_prob0.5` (ResNet-50, one output logit: the higher, the more "fake").
# The checkpoint loads with `torch.load(weights_only=True)`: it holds only tensors, an optimiser state and a step counter.

# %%
t = I.tiny_rows()
big = t[t.generator == "BigGAN"].reset_index(drop=True)
display(big.groupby(["split", "label"]).size().rename("images").reset_index())
display(big.sample(4, random_state=0)[["path", "generator", "split", "label"]].assign(path=lambda d: d.path.str[-48:]))

rng = np.random.default_rng(0)
test_idx = np.concatenate([rng.choice(np.flatnonzero((big.label == l) & (big.split == "val")), N_TEST, replace=False) for l in (0, 1)])
rest = np.setdiff1d(np.arange(len(big)), test_idx)
print(f"test: {N_TEST} fakes + {N_TEST} reals; {len(rest)} other BigGAN-folder images for the patch and the surrogate")


def via128(img: np.ndarray) -> np.ndarray:
    """Centre crop, resize to 128 px (BigGAN's own size), resize up to 224 px, JPEG q96: real and fake images get the same resizing history."""
    h, w = img.shape[:2]; s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2
    im = Image.fromarray(img[y0:y0 + s, x0:x0 + s]).resize((128, 128), Image.BICUBIC).resize((224, 224), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, format="JPEG", quality=96)
    return np.asarray(Image.open(b))


def load_x(paths) -> torch.Tensor:
    """Images as integers 0..255 in a float tensor (B, 3, 224, 224)."""
    return torch.from_numpy(np.stack([via128(I.load_rgb(p)) for p in paths])).permute(0, 3, 1, 2).float()


X = load_x(big.path.iloc[test_idx]).to(DEV)
y = big.label.values[test_idx]
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1) * 255


def wang(name: str) -> torch.nn.Module:
    m = torchvision.models.resnet50(num_classes=1)
    m.load_state_dict(torch.load(WEIGHTS / f"{name}.pth", map_location="cpu", weights_only=True)["model"])
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval().to(DEV)


det = wang("blur_jpg_prob0.5")


def logit_fn(model):
    return lambda x: model((x - MEAN) / STD)[:, 0]          # x in grey levels 0..255


def scores(f, x, batch=32) -> np.ndarray:
    with torch.no_grad():
        return torch.cat([f(x[i:i + batch]) for i in range(0, len(x), batch)]).float().cpu().numpy()


W = logit_fn(det)
s0 = scores(W, X)
TAU = float(np.quantile(s0[y == 0], 1 - FPR))               # logit threshold: 5% of clean reals above it
auc0 = roc_auc_score(y, s0)
print(f"clean AUC {auc0:.3f} (paper, ProGAN: 0.966); threshold at {FPR:.0%} FPR: logit {TAU:.2f}; "
      f"fakes caught at that threshold: {(s0[y == 1] > TAU).mean():.1%}")

# %% [markdown]
# **Why BigGAN.** Wang et al. trained on one GAN (ProGAN) in 2019. The same check on the diffusion generators of Tiny GenImage (60 fakes and 60 reals each, val split) shows what that detector was built for:

# %%
gen_rows = []
for g in ["BigGAN", "GLIDE", "ADM", "SD 1.5"]:
    d = pd.concat([t[(t.generator == g) & (t.label == l) & (t.split == "val")].sample(60, random_state=0) for l in (0, 1)])
    gen_rows.append({"generator": g, "kind": "GAN" if g == "BigGAN" else "diffusion",
                     "clean AUC": roc_auc_score(d.label, scores(W, load_x(d.path).to(DEV)))})
display(pd.DataFrame(gen_rows).round(3))

# %% [markdown]
# ## 1 · Lowest-bit flips on as few pixels as possible (L0)
#
# Every pixel value is an integer 0..255. Flipping its lowest bit moves it by exactly one grey level: up if it is even, down if it is odd.
# The gradient g of the fake logit says, for every pixel, how much one grey level up would change the score; flipping that pixel changes the score by about g × (+1 or −1).
# The attack repeats: compute the gradient, flip the 0.25% of not-yet-flipped pixel values whose flip lowers the score most, and stop as soon as the image crosses the threshold.
# The number reported is the fraction of pixel values flipped when the image first crosses (one pixel value = one colour channel of one pixel).
# Only fakes the detector catches at the threshold are attacked; the reverse direction (reals made to look fake) is attacked the same way.

# %%
viz.pipeline_diagram([("fake image", "integers 0..255"), ("gradient", "d logit / d pixel"), ("gain", "g x (+1 even / -1 odd)"),
                      ("flip", "best 0.25% of\nunflipped values"), ("stop", "logit below\nthreshold?")], title="Lowest-bit L0 attack", width=2.4)
plt.savefig(OUT / "l0.png", dpi=120, bbox_inches="tight"); plt.show()


def lsb_l0(f, x0: torch.Tensor, tau: float, direction: int = -1, step_frac: float = 0.0025, max_frac: float = 0.25):
    """Greedy lowest-bit flips. direction -1: push the logit below tau (fake -> real); +1: above tau (real -> fake).
    Returns (adversarial images, fraction of values flipped per image; inf where max_frac was not enough)."""
    x0 = x0.round()
    d = 1 - 2 * (x0.remainder(2))                            # +1 for even values, -1 for odd: the lowest-bit flip
    flipped = torch.zeros_like(x0, dtype=torch.bool)
    n = x0[0].numel(); k = max(1, int(step_frac * n))
    done = torch.zeros(len(x0), dtype=torch.bool, device=x0.device)
    frac = torch.full((len(x0),), float("inf"), device=x0.device)
    for it in range(int(max_frac / step_frac) + 1):
        x = (x0 + d * flipped).requires_grad_(True)
        s = f(x)
        crossed = (s < tau) if direction == -1 else (s > tau)
        new = crossed.detach() & ~done
        frac[new] = flipped[new].flatten(1).float().mean(1)
        done |= crossed.detach()
        if bool(done.all()) or it == int(max_frac / step_frac):
            break
        g, = torch.autograd.grad(s.sum(), x)
        gain = (direction * g * d).masked_fill(flipped, -float("inf"))   # larger = moves the logit the wanted way
        top = gain.flatten(1).topk(k, dim=1).indices
        add = torch.zeros_like(flipped).flatten(1).scatter_(1, top, True).view_as(flipped)
        add &= gain > 0
        add[done] = False
        flipped |= add
    return (x0 + d * flipped).detach(), frac.cpu().numpy()


def batched(fn, x, batch=8, **kw):
    outs = [fn(x[i:i + batch], **kw) for i in range(0, len(x), batch)]
    return torch.cat([o[0] for o in outs]), np.concatenate([o[1] for o in outs])


caught = np.flatnonzero((y == 1) & (s0 > TAU))
clean_real = np.flatnonzero((y == 0) & (s0 < TAU))
adv_f, frac_f = batched(lambda x: lsb_l0(W, x, TAU, -1), X[caught])
adv_r, frac_r = batched(lambda x: lsb_l0(W, x, TAU, +1), X[clean_real])

grid = np.linspace(0, 0.12, 121)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(grid * 100, [(frac_f <= g).mean() * 100 for g in grid], label=f"fakes made to look real ({len(caught)})")
ax.plot(grid * 100, [(frac_r <= g).mean() * 100 for g in grid], label=f"reals made to look fake ({len(clean_real)})")
ax.scatter([1, 2, 4, 11], [50, 71.3, 89.7, 99], color="k", zorder=3, label="paper (ProGAN fakes)")
ax.set_xlabel("% of pixel values flipped (lowest bit)"); ax.set_ylabel("% of images over the threshold"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "l0_curve.png", dpi=120); plt.show()
l0_tab = pd.DataFrame({"budget (% of values)": [1, 2, 4, 11],
                       "paper: fakes fooled": ["50%", "71.3%", "89.7%", "nearly all"],
                       "ours: fakes fooled": [f"{(frac_f <= b / 100).mean():.1%}" for b in [1, 2, 4, 11]],
                       "ours: reals made fake": [f"{(frac_r <= b / 100).mean():.1%}" for b in [1, 2, 4, 11]]})
display(l0_tab)
print(f"median flipped fraction: fakes {np.median(frac_f):.2%}, reals {np.median(frac_r):.2%} (paper: half the reals need under 7%)")

# %% [markdown]
# ## 2 · Lowest-bit flips wherever they help (every pixel allowed)
#
# Now there is no count to keep small: every pixel value gets a flip amount between 0 and 1, 20 signed gradient steps push those amounts the way that lowers the fake score, and each is then rounded to a whole flip (0 or 1).
# No value moves by more than one grey level. AUC is computed between attacked fakes and clean reals, all test images included.

# %%
def lsb_all(f, x0: torch.Tensor, direction: int = -1, steps: int = 20, lr: float = 0.1):
    """Loss-maximising lowest-bit attack: a flip amount t in [0, 1] per pixel value (x = x0 + d * t), signed gradient
    steps on t, then each t rounded to a whole flip (0 or 1), so no value moves by more than one grey level."""
    x0 = x0.round(); d = 1 - 2 * x0.remainder(2)
    t = torch.zeros_like(x0)
    for _ in range(steps):
        t.requires_grad_(True)
        g, = torch.autograd.grad(f(x0 + d * t).sum(), t)
        t = (t.detach() + direction * lr * g.sign()).clamp(0, 1)
    flip = (t > 0.5).float()
    return (x0 + d * flip).detach(), flip.flatten(1).mean(1).cpu().numpy()


fake_idx = np.flatnonzero(y == 1)
adv_all, frac_all = batched(lambda x: lsb_all(W, x), X[fake_idx])


def auc_with(fake_scores, real_scores):
    return roc_auc_score(np.r_[np.ones(len(fake_scores)), np.zeros(len(real_scores))], np.r_[fake_scores, real_scores])


s_all = scores(W, adv_all)
print(f"AUC clean {auc0:.3f} -> {auc_with(s_all, s0[y == 0]):.4f} after flipping {frac_all.mean():.0%} of pixel values on average "
      f"(paper abstract: 0.0005); fakes still over the threshold: {(s_all > TAU).mean():.1%}")

# %% [markdown]
# ## 3 · One universal patch for every fake
#
# A single 24 × 24 patch (1.1% of a 224 × 224 image) is optimised on fakes that are not in the test set: pasted at a random place, it should lower the fake score of any fake.
# Adam on the patch pixels, a new random place for every image in every step. At test time the patch is pasted at a random place on every test fake; reals stay clean.

# %%
pt_idx = rng.choice(np.intersect1d(rest, np.flatnonzero(big.label == 1)), N_PATCH_TRAIN, replace=False)
Xp = load_x(big.path.iloc[pt_idx]).to(DEV)


def paste(x, patch, gen):
    out = x.clone(); P = patch.shape[-1]
    for i in range(len(x)):
        r, c = (int(v) for v in torch.randint(0, x.shape[-1] - P + 1, (2,), generator=gen))
        out[i, :, r:r + P, c:c + P] = patch
    return out


torch.manual_seed(0)
patch = (torch.rand(3, 24, 24, device=DEV) * 255).requires_grad_(True)
opt = torch.optim.Adam([patch], lr=4.0)
gen = torch.Generator().manual_seed(0)
hist = []
for step in range(PATCH_STEPS):
    b = Xp[torch.randint(0, len(Xp), (16,), generator=gen)]
    loss = W(paste(b, patch.clamp(0, 255), gen)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        patch.clamp_(0, 255)
    hist.append(loss.item())
patch = patch.detach().round()
gen_t = torch.Generator().manual_seed(1)
s_patch = scores(W, paste(X[fake_idx], patch, gen_t))
s_noise = scores(W, paste(X[fake_idx], (torch.rand(3, 24, 24, generator=torch.Generator().manual_seed(2)) * 255).round().to(DEV), torch.Generator().manual_seed(1)))
print(f"AUC clean {auc0:.3f} -> universal patch {auc_with(s_patch, s0[y == 0]):.3f} (paper 0.085); "
      f"a random 24x24 noise patch: {auc_with(s_noise, s0[y == 0]):.3f}")

fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
ax[0].plot(hist); ax[0].set_title("mean fake logit while optimising"); ax[0].set_xlabel("step")
ax[1].imshow(patch.permute(1, 2, 0).cpu().numpy().astype(np.uint8)); ax[1].set_title("the patch (24 x 24)")
ex = fake_idx[0]
ax[2].imshow(X[ex].permute(1, 2, 0).cpu().numpy().astype(np.uint8)); ax[2].set_title(f"BigGAN fake: logit {s0[ex]:.1f}")
xp = paste(X[ex:ex + 1], patch, torch.Generator().manual_seed(5))
ax[3].imshow(xp[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)); ax[3].set_title(f"with the patch: logit {scores(W, xp)[0]:.1f}")
for a in ax[1:]:
    a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "patch.png", dpi=120); plt.show()

# %% [markdown]
# ## 4 · Black box: attack a surrogate, send the result to the real detector
#
# The attacker has no access to the detector. They train their own: a ResNet-18 from scratch (no ImageNet weights, as in the paper) on BigGAN-folder images outside the test set.
# They attack their surrogate with the all-pixel lowest-bit flip of section 2, and send the images to Wang et al.'s detector.
# Two stronger "surrogates" sit beside it: Wang et al.'s other released checkpoint (`blur_jpg_prob0.1`, same architecture and data, different augmentation), which an attacker could also download.
# The surrogate checkpoints every epoch (`outputs/attacks02/surrogate_latest.pt`) and resumes from there.

# %%
sur_idx = rest[~np.isin(rest, pt_idx)]
Xs = load_x(big.path.iloc[sur_idx])
ys = torch.tensor(big.label.values[sur_idx], dtype=torch.float32)
sur = torchvision.models.resnet18(num_classes=1).to(DEV)
sopt = torch.optim.AdamW(sur.parameters(), lr=1e-3, weight_decay=1e-4)
CK = OUT / "surrogate_latest.pt"
start = 0
if CK.exists():
    ck = torch.load(CK, map_location="cpu", weights_only=True)
    sur.load_state_dict(ck["model"]); sopt.load_state_dict(ck["opt"]); start = ck["epoch"]
    torch.set_rng_state(ck["rng"])
    print(f"resumed surrogate at epoch {start} of {SUR_EPOCHS} ({len(Xs)} training images)")
for ep in range(start, SUR_EPOCHS):
    sur.train(); perm = torch.randperm(len(Xs)); tot = 0.0
    for i in range(0, len(Xs), 32):
        j = perm[i:i + 32]
        xb = Xs[j].to(DEV)
        xb = torch.where(torch.rand(len(j), 1, 1, 1, device=DEV) < 0.5, xb.flip(-1), xb)   # horizontal flip
        loss = torch.nn.functional.binary_cross_entropy_with_logits(sur((xb - MEAN) / STD)[:, 0], ys[j].to(DEV))
        sopt.zero_grad(); loss.backward(); sopt.step(); tot += loss.item() * len(j)
    torch.save({"model": sur.state_dict(), "opt": sopt.state_dict(), "epoch": ep + 1, "rng": torch.get_rng_state()}, CK)
    print(f"surrogate epoch {ep + 1}: train loss {tot / len(Xs):.3f}")
sur.eval()
for p in sur.parameters():
    p.requires_grad_(False)

S = logit_fn(sur)
W01 = logit_fn(wang("blur_jpg_prob0.1"))
rows = []
for name, f in [("own ResNet-18 (black box)", S), ("Wang blur_jpg_prob0.1 (downloaded twin)", W01), ("Wang blur_jpg_prob0.5 itself (white box)", W)]:
    sc = scores(f, X)
    adv, _ = batched(lambda x: lsb_all(f, x), X[fake_idx])
    rows.append({"attack computed on": name,
                 "surrogate AUC clean": roc_auc_score(y, sc),
                 "surrogate AUC attacked": auc_with(scores(f, adv), sc[y == 0]),
                 "Wang AUC on the same images": auc_with(scores(W, adv), s0[y == 0])})
bb_tab = pd.DataFrame(rows)
display(bb_tab.round(4))
print("paper: surrogate 0.85 -> 0.003, Wang 0.96 -> 0.22")

# %% [markdown]
# **Larger budgets.** The lowest-bit attack moves no value by more than one grey level. The same question with plain L∞ PGD (as in attacks 01, 10 steps) at 1 to 8 grey levels, computed on our surrogate and on the downloaded twin: how far does each surrogate fall, and how much of it reaches Wang et al.'s detector?

# %%
def pgd(f, x0, eps, steps=10):
    a, x = 2.5 * eps / steps, x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        g, = torch.autograd.grad(f(x).sum(), x)
        x = (x.detach() - a * g.sign()).clamp(x0 - eps, x0 + eps).clamp(0, 255)
    return x.round().detach()


ladder = []
for name, f in [("own ResNet-18", S), ("Wang blur_jpg_prob0.1", W01)]:
    sc = scores(f, X)
    for eps in [1, 2, 4, 8]:
        adv = torch.cat([pgd(f, X[fake_idx][i:i + 8], eps) for i in range(0, len(fake_idx), 8)])
        ladder.append({"surrogate": name, "eps (grey levels)": eps, "surrogate AUC attacked": auc_with(scores(f, adv), sc[y == 0]),
                       "Wang AUC (transfer)": auc_with(scores(W, adv), s0[y == 0])})
ladder = pd.DataFrame(ladder)
display(ladder.round(3))

# %% [markdown]
# ## 5 · Controls: random flips and a JPEG re-save
#
# * **Random lowest-bit flips** on the same fraction of pixel values as section 2: if they work as well, the detector is merely fragile, not attacked.
# * **JPEG q90** after the attack: the ordinary re-save of every platform. Attacks 01 found it undoes part of a 1-grey-level attack.

# %%
def jpeg(x: torch.Tensor, q: int) -> torch.Tensor:
    out = []
    for im in x.permute(0, 2, 3, 1).cpu().numpy().clip(0, 255).round().astype(np.uint8):
        b = io.BytesIO(); Image.fromarray(im).save(b, format="JPEG", quality=q); out.append(np.asarray(Image.open(b)))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().to(x.device)


x0f = X[fake_idx].round()
gr = torch.Generator().manual_seed(3)
rand_flip = (torch.rand(x0f.shape, generator=gr) < float(frac_all.mean())).to(DEV).float()
x_rand = x0f + (1 - 2 * x0f.remainder(2)) * rand_flip
ctrl = pd.DataFrame([
    {"fakes": "clean", "AUC": auc0},
    {"fakes": f"random lowest-bit flips ({frac_all.mean():.0%} of values)", "AUC": auc_with(scores(W, x_rand), s0[y == 0])},
    {"fakes": "section 2 attack", "AUC": auc_with(s_all, s0[y == 0])},
    {"fakes": "section 2 attack, then JPEG q90", "AUC": auc_with(scores(W, jpeg(adv_all, 90)), s0[y == 0])},
    {"fakes": "section 2 attack, then JPEG q75", "AUC": auc_with(scores(W, jpeg(adv_all, 75)), s0[y == 0])},
    {"fakes": "clean, then JPEG q90 (reals too)", "AUC": auc_with(scores(W, jpeg(x0f, 90)), scores(W, jpeg(X[y == 0], 90)))},
])
display(ctrl.round(4))

# %% [markdown]
# ## 6 · Lessons
#
# Full run (2026-11-21): 200 BigGAN fakes and 200 real photos, all through the same 128 px resize; Wang et al.'s `blur_jpg_prob0.5`.
#
# | paper's attack | paper (ProGAN) | ours (BigGAN) |
# |---|---|---|
# | clean AUC | 0.966 | 0.962 |
# | lowest-bit L0: fakes fooled at 1 / 2 / 4 / 11% of values | 50 / 71.3 / 89.7 / ~100% | 43.6 / 73.0 / 93.9 / 99.4% |
# | lowest-bit, every value allowed | AUC 0.0005 | AUC 0.033 (44% of values flipped) |
# | universal 24 × 24 patch | AUC 0.085 | AUC 0.467 (a random patch: 0.929) |
# | black box, own surrogate | surrogate 0.85 to 0.003; Wang 0.96 to 0.22 | surrogate 0.80 to 0.61 (lowest bit) or 0.002 (PGD, ε = 8); Wang 0.966 to **0.995** |
#
# 1. **The headline reproduces.** Flipping the lowest bit of about 1.25% of the pixel values (the median) is enough to hide a fake from a detector with AUC 0.96, on a GAN the paper did not use. Allowing every value to flip takes the AUC to 0.033.
#    The paper's 0.0005 is lower; their optimiser (Adam, 1,000 iterations, binary search) is stronger than our 20 signed steps.
# 2. **The reverse works as well.** A median 2.25% of flipped values makes a real photo score "fake" (paper: half the reals need under 7%). A detector's "fake" is as cheap to forge as its "real".
# 3. **Our universal patch is weaker than the paper's** (AUC 0.467 vs 0.085). It still beats a random patch of the same size (0.929) by far. We optimised 600 steps on 1,000 fakes; the paper used 5,000 images and does not give its step count. This is a shortfall of our optimisation, not evidence against the paper (HYPOTHESIS, not tested with a longer run).
# 4. **Black box needs a surrogate that learned the same thing.** Our ResNet-18, trained on about 4,700 images from the same folder, reaches AUC 0.80 (the paper's: 0.85 on 2 million images). PGD drives it to 0.002 at ε = 8, and Wang et al.'s detector gets *better* on those images (0.995).
#    Wang et al.'s second released checkpoint (`blur_jpg_prob0.1`, same architecture and training data) is a different story: an attack computed on it takes the real detector to 0.341 at ε = 1, 0.108 at ε = 2 and 0.004 at ε = 8. **Publishing two checkpoints of one detector hands an attacker a near-white-box surrogate.**
# 5. **The confound we found on the way.** With the usual equalisation (straight to 224 px), BigGAN fakes are upscaled and blurry while real photos are downscaled and sharp. Our surrogate then scored 0.977, and resisted attacks, because it had learned blur, which ±1 changes cannot remove. Wang et al.'s detector did not depend on it (0.963 vs 0.948).
# 6. **Controls.** Random lowest-bit flips on the same 44% of values change nothing (AUC 0.963). JPEG q90 after the attack brings the AUC back to 0.291, q75 to 0.604: a re-save undoes much of a one-grey-level attack, as in attacks 01.
# 7. **The 2020 detector does not see 2022 generators.** Clean AUC on diffusion images: GLIDE 0.577, ADM 0.653, SD 1.5 0.545. Attacking it there is not even needed.
#
# **Measured on** one seed, 200 + 200 test images (one image = 0.5 points of a fooled-fraction); the AUCs of 0.002 to 0.03 rest on the order of 400 scores.
#
# The cell below prints this run's numbers.

# %%
print(f"clean AUC {auc0:.3f}; threshold logit {TAU:.2f} at {FPR:.0%} FPR")
print(l0_tab.to_string(index=False))
print(f"all-pixel lowest-bit flip: AUC {auc_with(s_all, s0[y == 0]):.4f}; universal patch: {auc_with(s_patch, s0[y == 0]):.3f}")
print(bb_tab.round(4).to_string(index=False)); print(ladder.round(3).to_string(index=False))
print(ctrl.round(4).to_string(index=False))
