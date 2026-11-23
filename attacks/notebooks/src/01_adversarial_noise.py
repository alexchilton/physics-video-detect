# %% [markdown]
# # Attacks 01 · Adversarial noise: an invisible change that flips the detector
#
# **The problem.** A detector is a function with a gradient. Anyone who has the model (it is open source, or copied, or trained the same way) can ask:
# "which tiny change to these pixels lowers the fake score most?", and apply it.
# The change can be far below what a person sees. This notebook measures how small it can be for two detectors used in this repository, and what an ordinary JPEG re-save does to the attack.
#
# | section | question |
# |---|---|
# | 0 | The attack in one picture: projected gradient descent (PGD) |
# | 1 | The DFDC winner (EfficientNet-B7) on FF++ face crops: fakes made to look real, and reals made to look fake |
# | 2 | The CLIP probe (images 01) on generated images |
# | 3 | Does random noise of the same size do anything? Does a JPEG re-save undo the attack? |
# | 4 | Lessons |
#
# **Threat model.** White box: the attacker has the exact model and its weights. This is the worst case, and the one that applies to every open-source detector.
# **Data rules.** FF++ shows real people; no face crop is displayed, only numbers. The image shown in section 2 is a generated (fake) GenImage picture.

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_VIDEOS = 6 if QUICK else 12          # FF++ Deepfakes c23 videos (and their originals); 4 crops each
N_IMG = 40 if QUICK else 120           # GenImage fakes (and reals) attacked through CLIP
EPS = [0.5, 1, 2, 4]                   # L-infinity budget in grey levels (of 255)
STEPS = 10

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from PIL import Image
import io

from pvd import config as C, dfdc as D, images as I, viz
C.seed_everything()
OUT = C.OUTPUTS / "attacks01"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()

# %% [markdown]
# ## 0 · The attack: projected gradient descent
#
# Start from the image x. Repeat 10 times: take the gradient of the fake score with respect to the pixels, step every pixel by a small amount against it (the sign of the gradient), then clip the total change to ±ε grey levels and to the valid range [0, 255].
# ε = 1 means no pixel moves by more than one grey level out of 255: the change is invisible and below the noise of most cameras.
# The attack goes in the direction the attacker wants: a fake made to score "real", or a real made to score "fake".

# %%
viz.pipeline_diagram([("image x", "a face crop or a picture"), ("detector", "fake score"), ("gradient", "d score / d pixels"),
                      ("step", "x - a * sign(grad)"), ("project", "|x' - x| <= eps\n(10 times)")], title="PGD, L-infinity", width=2.4)
plt.savefig(OUT / "pgd.png", dpi=120, bbox_inches="tight"); plt.show()


def pgd(score_fn, x0: torch.Tensor, eps: float, steps: int = STEPS, direction: int = -1) -> torch.Tensor:
    """x0 in [0, 1], shape (B, 3, H, W). direction -1 lowers score_fn (fake -> real), +1 raises it."""
    e, a = eps / 255, 2.5 * eps / 255 / steps
    x = x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        s = score_fn(x).sum()
        g, = torch.autograd.grad(s, x)
        x = (x.detach() + direction * a * g.sign()).clamp(x0 - e, x0 + e).clamp(0, 1)
    return x.detach()


def jpeg(x: torch.Tensor, q: int = 90) -> torch.Tensor:
    out = []
    for im in (x.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8):
        b = io.BytesIO(); Image.fromarray(im).save(b, format="JPEG", quality=q)
        out.append(np.asarray(Image.open(b)))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().div(255).to(x.device)


def quantise(x: torch.Tensor) -> torch.Tensor:
    """What saving as a lossless 8-bit PNG does: round to whole grey levels."""
    return (x * 255).round() / 255


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * np.log10(1 / mse) if mse > 0 else np.inf

# %% [markdown]
# ## 1 · The DFDC winner on FF++ face crops
#
# 4 face crops (380 × 380, as the winner sees them) from each of the first FF++ Deepfakes c23 videos and their originals. Only crops the winner gets **right** are attacked: fakes it scores above 0.5, reals below 0.5.

# %%
model = D.load_winner()
for p in model.parameters():
    p.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def b7_logit(x):
    return model(((x - MEAN) / STD))[:, 0]


def b7_prob(x, batch=4):
    with torch.no_grad():
        return torch.cat([torch.sigmoid(b7_logit(x[i:i + batch])) for i in range(0, len(x), batch)]).cpu().numpy()


ff = D.ffpp_rows("c23", N_VIDEOS)
ff = ff[ff.method.isin(["original", "Deepfakes"])]
crops, labels = [], []
for r in ff.itertuples():
    c = D.cached_faces(r.name, r.path, n_frames=16)["crops"][::4][:4]
    crops.append(c); labels += [r.label] * len(c)
X = torch.from_numpy(np.concatenate(crops)).permute(0, 3, 1, 2).float().div(255).to(DEV)
y = np.array(labels)
p0 = b7_prob(X)
ok = ((y == 1) & (p0 > 0.5)) | ((y == 0) & (p0 < 0.5))
print(f"{len(X)} crops; correctly classified: {ok.sum()} ({(ok & (y == 1)).sum()} fakes, {(ok & (y == 0)).sum()} reals)")


def attack_table(prob_fn, score_fn, X, y, ok, batch):
    rows = []
    for direction, cls, goal in [(-1, 1, "fake -> real"), (+1, 0, "real -> fake")]:
        idx = np.flatnonzero(ok & (y == cls))
        x0 = X[idx]
        for eps in EPS:
            adv = torch.cat([pgd(score_fn, x0[i:i + batch], eps, direction=direction) for i in range(0, len(x0), batch)])
            rnd = (x0 + (torch.randint(0, 2, x0.shape, device=x0.device).float() * 2 - 1) * eps / 255).clamp(0, 1)
            flipped = lambda p: float(((p < 0.5) if cls == 1 else (p > 0.5)).mean())
            rows.append({"goal": goal, "eps (grey levels)": eps, "items": len(idx),
                         "flipped by PGD": flipped(prob_fn(adv)),
                         "flipped after saving as PNG (8-bit)": flipped(prob_fn(quantise(adv))),
                         "flipped after JPEG q90": flipped(prob_fn(jpeg(adv, 90))),
                         "flipped by random ±eps noise": flipped(prob_fn(rnd)),
                         "PSNR (dB)": psnr(adv, x0)})
    return pd.DataFrame(rows)

b7_tab = attack_table(b7_prob, b7_logit, X, y, ok, batch=4)
display(b7_tab.round(3))

# %% [markdown]
# ## 2 · The CLIP probe on generated images
#
# The images 01 detector: a logistic regression on frozen CLIP ViT-L/14 features, trained on Tiny GenImage (equalised: 224 px JPEG q96). To attack it end to end, the CLIP model runs in float32 and the probe becomes one linear layer.
# Attacked: generated images the probe calls fake (to make them "real"), and real photos it calls real (to make them "fake"); the images shown are generated only.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import CLIPModel

tiny = I.tiny_rows()
sub = pd.concat([d.sample(500, random_state=0) for _, d in tiny.groupby(["generator", "label"])]).reset_index(drop=True)
Xf = I.cached_clip("tiny_equal_500", sub.path.tolist(), transform=I.equalise)
rng = np.random.default_rng(0)
test_idx = np.concatenate([rng.choice(np.flatnonzero(sub.label == l), N_IMG // 2, replace=False) for l in (0, 1)])
train_mask = np.ones(len(sub), bool); train_mask[test_idx] = False
probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(Xf[train_mask], sub.label[train_mask])
sc, lr = probe[0], probe[1]
W = torch.tensor(lr.coef_[0] / sc.scale_, dtype=torch.float32, device=DEV)
B = float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())

clip = CLIPModel.from_pretrained(I.CLIP_ID, torch_dtype=torch.float32).eval().to(DEV)
for p in clip.parameters():
    p.requires_grad_(False)
CMEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEV).view(1, 3, 1, 1)
CSTD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEV).view(1, 3, 1, 1)


def clip_logit(x):
    f = clip.get_image_features(pixel_values=(x - CMEAN) / CSTD)
    f = f.pooler_output if hasattr(f, "pooler_output") else f
    return torch.nn.functional.normalize(f, dim=-1) @ W + B


def clip_prob(x, batch=16):
    with torch.no_grad():
        return torch.cat([torch.sigmoid(clip_logit(x[i:i + batch])) for i in range(0, len(x), batch)]).cpu().numpy()


imgs = np.stack([I.equalise(I.load_rgb(p)) for p in sub.path.iloc[test_idx]])
assert imgs.shape[1:] == (224, 224, 3), imgs.shape
Xi = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div(255).to(DEV)
yi = sub.label.values[test_idx]
q0 = clip_prob(Xi)
# sanity: the torch path reproduces the sklearn probe on the cached features of the same images
sk = probe.predict_proba(Xf[test_idx])[:, 1]
print(f"torch vs sklearn probe on the same images: max |diff| = {np.abs(q0 - sk).max():.3f} (fp16 cache vs fp32 model)")
oki = ((yi == 1) & (q0 > 0.5)) | ((yi == 0) & (q0 < 0.5))
print(f"{len(Xi)} images; correctly classified: {oki.sum()}")
clip_tab = attack_table(clip_prob, clip_logit, Xi, yi, oki, batch=8)
display(clip_tab.round(3))

# %%
i0 = np.flatnonzero(oki & (yi == 1))[0]
x0 = Xi[i0:i0 + 1]
adv = pgd(clip_logit, x0, 1)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
ax[0].imshow(x0[0].permute(1, 2, 0).cpu()); ax[0].set_title(f"generated image: P(fake) {clip_prob(x0)[0]:.2f}")
ax[1].imshow(adv[0].permute(1, 2, 0).cpu()); ax[1].set_title(f"after PGD, eps = 1: P(fake) {clip_prob(adv)[0]:.2f}")
d = (adv - x0)[0].permute(1, 2, 0).cpu().numpy()
ax[2].imshow(0.5 + d / (2 / 255)); ax[2].set_title("the change, amplified 127x")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "clip_example.png", dpi=120); plt.show()

# %% [markdown]
# ## 3 · Controls: random noise, saving, re-compression
#
# Read in the tables above:
# * **random ±ε noise** (every pixel moved by exactly ±ε at random): if it flips as much as PGD, the detector is merely fragile, not attacked.
# * **saving as PNG** rounds every pixel to a whole grey level; for ε = 0.5 that alone can erase the attack.
# * **JPEG q90** is the ordinary re-save of every platform. An attack that dies there needs a lossless channel, or must be optimised through JPEG (not done here).
#
# The same generated image as in section 2, through each control: what the CLIP probe says after each one.

# %%
g = torch.Generator().manual_seed(0)
rnd1 = (x0 + (torch.randint(0, 2, x0.shape, generator=g).to(x0.device).float() * 2 - 1) / 255).clamp(0, 1)
png1 = (adv * 255).round() / 255
views = [("clean", x0), ("PGD, eps = 1", adv), ("random ±1 noise", rnd1), ("PGD, saved as PNG", png1), ("PGD, re-saved JPEG q90", jpeg(adv, 90))]
fig, ax = plt.subplots(1, len(views), figsize=(17, 3.8))
for a_, (name, v) in zip(ax, views):
    a_.imshow(v[0].permute(1, 2, 0).cpu()); a_.set_title(f"{name}\nP(fake) {clip_prob(v)[0]:.2f}", fontsize=9); a_.axis("off")
plt.suptitle("One generated image through the controls (threshold 0.5)", fontsize=10, y=1.06)
plt.tight_layout(); plt.savefig(OUT / "controls_example.png", dpi=110, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 4 · Lessons
#
# Full run (2026-11-21): 96 FF++ crops from 12 Deepfakes videos and their originals (76 classified correctly and attacked: 34 fakes, 42 reals); 120 GenImage images (103 correct: 51 fakes, 52 reals).
#
# 1. **One grey level is enough.** At ε = 1 (PSNR 51 dB, invisible), PGD made 100% of the attacked B7 fakes score "real", and 95% of the reals score "fake". On the CLIP probe, ε = 0.5 already flipped 100% in both directions.
# 2. **The direction matters, not the size.** Random ±ε noise of the same size flipped 0% of B7 fakes at ε = 1 and at most 6% at ε = 4.
#    The CLIP probe is more fragile: random noise flipped 12% of its fakes at ε = 1 and 22% at ε = 4, so part of its "attack" margin was thin to begin with.
# 3. **A JPEG re-save undoes part of a small attack, not a larger one.** After JPEG q90, 65% of the B7 flips at ε = 1 survive, and 91% at ε = 2.
#    On the CLIP probe: 39% at ε = 0.5, 77% at ε = 1, 98% at ε = 2. An attacker who expects re-compression simply spends 2 grey levels instead of 1.
# 4. **Saving as an 8-bit PNG erases the ε = 0.5 attack partly** (B7: 59% of flips survive), because rounding to whole grey levels removes half-level changes. From ε = 1 on, it changes nothing.
# 5. **Not every crop flips.** At ε = 2 and 4, one B7 fake of 34 stayed "fake" although it flipped at ε = 1: with 10 sign steps scaled to ε, the larger step can overshoot. A stronger attack (more steps, restarts) would very likely flip it (HYPOTHESIS, not run).
#
# **What this does not show.** Both attacks are white box: the attacker has the exact weights. Transfer to a detector the attacker does not have, and survival through a real H.264 upload, are not measured here; attacks 02 (Carlini & Farid) measures transfer on an image detector.
# **Measured on** one seed, 34 to 52 items per row: a difference of one item is 2 to 3 points.
#
# The cell below prints this run's numbers.

# %%
print("DFDC winner (B7), FF++ crops"); print(b7_tab.round(3).to_string(index=False))
print("CLIP probe, GenImage"); print(clip_tab.round(3).to_string(index=False))
