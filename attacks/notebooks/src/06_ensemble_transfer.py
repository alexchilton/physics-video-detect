# %% [markdown]
# # Attacks 06 · One change against several models (Liu et al. 2017)
#
# **The question.** If a platform runs several detectors, does an attacker need a separate change for each? And can a change made on models the attacker has fool a model they do not have?
#
# **The paper.** Y. Liu, X. Chen, C. Liu, D. Song, "Delving into Transferable Adversarial Examples and Black-box Attacks", ICLR 2017 ([arXiv 1611.02770](https://arxiv.org/abs/1611.02770)).
# Its finding: an untargeted change made on one model often transfers, but a *targeted* one (a specific wrong answer) almost never does; a change computed on an **ensemble** of models transfers much better, including targeted, because it has to exploit what the models have in common.
#
# **The two ways to combine attacks.**
# * **Stack**: compute a change for model A and one for model B and add them. The changes interfere, and the sum is clipped back to ±ε.
# * **Joint (ensemble)**: compute *one* change that lowers the right answer of A, B and C at the same time (the sum of their losses), within the same ±ε.
#
# | section | question |
# |---|---|
# | 0 | Data, four models, the leave-one-out design |
# | 1 | Single-model, stacked and joint attacks, each tested on the held-out fourth model |
# | 2 | Targeted: can the joint change make the held-out model say one chosen class? |
# | 3 | Lessons |
#
# **Data.** As attacks 05: ImageNet training photos from Tiny GenImage (labels from the file names), four timm models. Nothing is shown except numbers.

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_IMG = 60 if QUICK else 120
EPS = [2, 4, 8]                        # grey levels of 255
STEPS = 10
MODELS = {"ResNet-50": "resnet50.a1_in1k", "ConvNeXt-T": "convnext_tiny.fb_in1k",
          "EfficientNet-B0": "efficientnet_b0.ra_in1k", "ViT-B/16": "vit_base_patch16_224.augreg2_in21k_ft_in1k"}

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from IPython.display import display
from PIL import Image
from timm.data import ImageNetInfo

from pvd import config as C, images as I, viz
C.seed_everything()
OUT = C.OUTPUTS / "attacks06"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()

# %% [markdown]
# ## 0 · Data and design
#
# Every image the four models all classify correctly is attacked. For each **held-out** model, the attacker may use only the other three.
#
# | column | meaning |
# |---|---|
# | held out | the model the attacker never touches; the change is judged on it |
# | attack | how the change was computed from the other three |
# | eps | budget in grey levels |
# | held-out accuracy | top-1 of the held-out model on the attacked images (1.0 = the attack failed everywhere) |
# | white-box accuracy | mean top-1 of the models the change was computed on |

# %%
info = ImageNetInfo()
idx = {s: i for i, s in enumerate(info.label_names())}
t = I.tiny_rows()
r = t[t.label == 0].copy()
r["synset"] = r.path.str.extract(r"(n\d{8})_")[0]
r = r.dropna(subset=["synset"]).drop_duplicates("path")
r["label"] = r.synset.map(idx).astype(int)
sub = r.sample(N_IMG, random_state=2).reset_index(drop=True)


def load(path, size=224):
    im = I.load_rgb(path); h, w = im.shape[:2]; s = min(h, w)
    im = Image.fromarray(im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]).resize((size, size), Image.BICUBIC)
    return np.asarray(im)


class Wrapped(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.m = timm.create_model(name, pretrained=True).eval()
        cfg = self.m.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.m((x - self.mean) / self.std)


nets = {k: Wrapped(v).to(DEV) for k, v in MODELS.items()}
for n in nets.values():
    for p in n.parameters():
        p.requires_grad_(False)


def predict(net, x, batch=50):
    with torch.no_grad():
        return torch.cat([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


X = torch.from_numpy(np.stack([load(p) for p in sub.path])).permute(0, 3, 1, 2).float().div(255).to(DEV)
y = torch.tensor(sub.label.values, device=DEV)
all_ok = torch.stack([predict(n, X) == y for n in nets.values()]).all(0)
X, y = X[all_ok], y[all_ok]
print(f"{int(all_ok.sum())} of {len(all_ok)} photos classified correctly by all four models")

# %% [markdown]
# **What is attacked.** Eight of the photos (ImageNet classes inside GenImage's real half), with their true class.

# %%
cls_name = lambda i: info.index_to_description(int(i)).split(",")[0]
fig, ax = plt.subplots(1, 8, figsize=(16, 2.6))
for k, a_ in enumerate(ax):
    a_.imshow(X[k].permute(1, 2, 0).cpu()); a_.set_title(cls_name(y[k]), fontsize=8); a_.axis("off")
plt.tight_layout(); plt.savefig(OUT / "photos.png", dpi=110); plt.show()

# %% [markdown]
# ## 1 · Single, stacked and joint attacks on the held-out model
#
# All attacks are PGD, 10 steps, untargeted (raise the loss of the true class), rounded to whole grey levels.
# * **single (best)**: the change computed on one of the three models; the table shows the one of the three that hurts the held-out model most (the attacker cannot know which in advance, so this flatters the single attack).
# * **stacked**: the three single changes added, then clipped to ±ε. Same budget as the others.
# * **joint**: one change against the sum of the three models' losses.

# %%
viz.pipeline_diagram([("photo", "true class"), ("models A, B, C", "the attacker has them"), ("loss", "sum of the\nthree losses"),
                      ("PGD", "one change\n|change| <= eps"), ("model D", "never touched:\nstill right?")], title="Joint (ensemble) attack", width=2.4)
plt.savefig(OUT / "joint.png", dpi=120, bbox_inches="tight"); plt.show()


def pgd(models, x0, y0, eps, target=None, steps=STEPS, batch=10):
    e, a = eps / 255, 2.5 * eps / 255 / steps
    out = []
    for i in range(0, len(x0), batch):
        xb0, yb = x0[i:i + batch], (y0 if target is None else target)[i:i + batch]
        x = xb0.clone()
        for _ in range(steps):
            x.requires_grad_(True)
            loss = sum(torch.nn.functional.cross_entropy(m(x), yb) for m in models)
            g, = torch.autograd.grad(loss, x)
            step = a * g.sign() if target is None else -a * g.sign()      # untargeted: up the true loss; targeted: down the target loss
            x = (x.detach() + step).clamp(xb0 - e, xb0 + e).clamp(0, 1)
        out.append(x.detach())
    return (torch.cat(out) * 255).round() / 255


def acc(net, x, yy):
    return float((predict(net, x) == yy).float().mean())


rows = []
for held, D in nets.items():
    others = {k: v for k, v in nets.items() if k != held}
    for eps in EPS:
        single = {k: pgd([m], X, y, eps) for k, m in others.items()}
        stacked = (X + sum(s - X for s in single.values())).clamp(X - eps / 255, X + eps / 255).clamp(0, 1)
        joint = pgd(list(others.values()), X, y, eps)
        best_k = min(single, key=lambda k: acc(D, single[k], y))
        for name, xa, wb in [(f"single (best: {best_k})", single[best_k], [others[best_k]]),
                             ("stacked (3 changes added)", stacked, list(others.values())),
                             ("joint (one change, 3 models)", joint, list(others.values()))]:
            rows.append({"held out": held, "eps": eps, "attack": name.split(" (best")[0] if name.startswith("single") else name,
                         "detail": name, "held-out accuracy": acc(D, xa, y), "white-box accuracy": np.mean([acc(m, xa, y) for m in wb])})
res = pd.DataFrame(rows)
display(res.pivot_table(index=["eps", "attack"], columns="held out", values="held-out accuracy", sort=False).round(3))

fig, ax = plt.subplots(1, len(EPS), figsize=(5 * len(EPS), 3.8), sharey=True)
for a, eps in zip(ax, EPS):
    d = res[res.eps == eps]
    for k, (atk, dd) in enumerate(d.groupby("attack", sort=False)):
        a.bar(np.arange(len(nets)) + 0.27 * k, dd["held-out accuracy"], width=0.27, label=atk)
    a.set_xticks(np.arange(len(nets)) + 0.27, list(nets), rotation=20); a.set_title(f"eps = {eps}: accuracy of the held-out model")
    a.set_ylim(0, 1)
ax[0].set_ylabel("top-1 on attacked photos"); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "transfer.png", dpi=120); plt.show()

# %% [markdown]
# ## 2 · Targeted: one chosen answer
#
# Harder: make the held-out model say one **specific** wrong class. Each photo gets a random target class; the attack lowers the loss of that class (10 steps, so a modest attack).
# The paper found that targeted changes made on a single model almost never transfer, and ensemble ones sometimes do.

# %%
gen = torch.Generator().manual_seed(0)
target = torch.randint(0, 1000, (len(X),), generator=gen).to(DEV)
target = torch.where(target == y, (target + 1) % 1000, target)
trows = []
for held, D in nets.items():
    others = {k: v for k, v in nets.items() if k != held}
    for eps in [4, 8]:
        for name, models in [("single (ResNet-50 or ConvNeXt-T)", [others.get("ResNet-50", others.get("ConvNeXt-T"))]), ("joint (3 models)", list(others.values()))]:
            xa = pgd(models, X, y, eps, target=target)
            trows.append({"held out": held, "eps": eps, "attack": name,
                          "white-box: target hit": float(np.mean([float((predict(m, xa) == target).float().mean()) for m in models])),
                          "held-out: target hit": float((predict(D, xa) == target).float().mean()),
                          "held-out: still right": acc(D, xa, y)})
tres = pd.DataFrame(trows)
display(tres.round(3))

# %% [markdown]
# **One targeted change, seen.** The first held-out model, the joint attack from the other three at eps = 8, on four photos: what each photo is, the class the attacker chose, and what the held-out model now says.

# %%
held = next(iter(nets)); models = [v for k, v in nets.items() if k != held]
xa = pgd(models, X[:4], y[:4], 8, target=target[:4]); pa = predict(nets[held], xa)
fig, ax = plt.subplots(2, 4, figsize=(13, 6.6))
for k in range(4):
    ax[0, k].imshow(X[k].permute(1, 2, 0).cpu()); ax[0, k].set_title(f"photo: {cls_name(y[k])}", fontsize=8)
    hit = "HIT" if pa[k] == target[k] else ("still right" if pa[k] == y[k] else "wrong, not the target")
    ax[1, k].imshow(xa[k].permute(1, 2, 0).cpu()); ax[1, k].set_title(f"target: {cls_name(target[k])}\n{held} says: {cls_name(pa[k])} ({hit})", fontsize=8)
for a_ in ax.flat: a_.axis("off")
plt.suptitle(f"Targeted, joint attack on three models, judged on the held-out {held} (eps = 8)", fontsize=10, y=1.0)
plt.tight_layout(); plt.savefig(OUT / "targeted_example.png", dpi=110); plt.show()

# %% [markdown]
# ## 3 · Lessons
#
# Full run 2026-11-22 (2 h 53 min on MPS): 120 photos, 99 classified correctly by all four models; PGD 10 steps; one seed. The cell below prints the numbers.
#
# 1. **One joint change beats separate changes against an unseen model, for CNNs.** At ε = 8 the held-out CNN keeps top-1 0.505-0.586 after the joint attack, 0.636-0.717 after the stacked one and 0.687-0.798 after the best single one (which the attacker could not even pick in advance). The paper's ensemble effect, reproduced.
# 2. **Stacking sits between the two.** On the held-out model it matches or beats the best single change in all 12 cells and loses to the joint change for the CNNs (ε = 8: 0.636-0.717 against 0.687-0.798 and 0.505-0.586). On the three attacked models it is stronger than the joint change (white-box accuracy 0.02-0.15 against 0.02-0.33), because each part was made for one model at full strength.
# 3. **The ViT is the hardest to reach from three CNN-heavy ensembles.** Held-out ViT-B/16 keeps 0.828 at ε = 8 after the joint attack (stacked 0.808, single 0.869). Its errors on the three others' changes are the least shared, so "what the models have in common" contains little of the ViT.
# 4. **The joint change pays for transfer with white-box strength:** at ε = 2, the three models it was made on still get 0.14-0.33 right, against 0.01-0.02 for a single model's own change. Ten steps split across three losses do less to each.
# 5. **Targeted transfer: almost never (1 of 99 photos, in one of 16 settings).** A random target class is hit on the attacked models 75-100% of the time and on the held-out model once in all 16 settings (0.01 in one). With 10 PGD steps at ε ≤ 8, our ensemble does not reach the targeted transfer the paper reports for its optimisation-based ensemble attack with a larger distortion; I have not run that version.
# 6. **For detectors:** running several *different* detectors raises the cost of an attack on a model the attacker does not have, but does not stop an untargeted one (41-50% of the held-out CNN's answers flip at ε = 8). A detector only needs an untargeted flip ("fake" -> anything else), which is the easy case.

# %%
print(res.pivot_table(index=["eps", "attack"], columns="held out", values="held-out accuracy", sort=False).round(3).to_string())
print(res[["held out", "eps", "detail", "white-box accuracy"]].round(3).to_string(index=False))
print(tres.round(3).to_string(index=False))
