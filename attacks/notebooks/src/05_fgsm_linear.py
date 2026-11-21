# %% [markdown]
# # Attacks 05 · Goodfellow et al. (2015): one gradient step, and why it works
#
# **The paper.** I. Goodfellow, J. Shlens, C. Szegedy, "Explaining and Harnessing Adversarial Examples", ICLR 2015 ([arXiv 1412.6572](https://arxiv.org/abs/1412.6572)).
# It introduced the **fast gradient sign method (FGSM)**: one step, x' = x + ε · sign(∇ₓ loss), and the famous panda that became a gibbon.
# Its explanation was surprising: not that networks are too *non*-linear, but that they are too **linear**. For a linear score w·x, the step ε · sign(w) moves the score by ε · ‖w‖₁, and ‖w‖₁ grows with the number of inputs. Many tiny changes add up.
#
# | section | question |
# |---|---|
# | 0 | Data and four ImageNet models |
# | 1 | FGSM: accuracy against ε, and random noise of the same size |
# | 2 | One example (an animal) before and after |
# | 3 | Does an FGSM image made on one model fool the others? |
# | 4 | Is the network locally linear? The predicted change ε · ‖∇‖₁ against the real one |
# | 5 | The dimension argument: does a bigger image need a smaller ε? (networks, then an exact linear model) |
# | 6 | Lessons |
#
# **Data.** The real photos of Tiny GenImage are ImageNet *training* photos whose file names carry the class (`n01440764_…` = tench). The four models were trained on them, so clean accuracy is optimistic; that does not matter for the attack, which only needs images the models get right.
# **Data rules.** The one example shown is an animal photo (ImageNet classes 0-397 are animals).

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_IMG = 100 if QUICK else 500
EPS = [0.25, 0.5, 1, 2, 4, 8]          # grey levels of 255
MODELS = ["resnet50.a1_in1k", "convnext_tiny.fb_in1k", "efficientnet_b0.ra_in1k", "vit_base_patch16_224.augreg2_in21k_ft_in1k"]
SHORT = {"resnet50.a1_in1k": "ResNet-50", "convnext_tiny.fb_in1k": "ConvNeXt-T", "efficientnet_b0.ra_in1k": "EfficientNet-B0",
         "vit_base_patch16_224.augreg2_in21k_ft_in1k": "ViT-B/16"}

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
OUT = C.OUTPUTS / "attacks05"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()

# %% [markdown]
# ## 0 · Data and models
#
# | column | meaning |
# |---|---|
# | path | the photo |
# | synset | ImageNet class id from the file name |
# | label | class index 0-999 |
# | class | class name |
#
# Every photo is centre-cropped and resized to 224 × 224. Each model gets its own normalisation inside the forward pass, so every attack works on pixels in [0, 1].

# %%
info = ImageNetInfo()
idx = {s: i for i, s in enumerate(info.label_names())}
t = I.tiny_rows()
r = t[t.label == 0].copy()
r["synset"] = r.path.str.extract(r"(n\d{8})_")[0]
r = r.dropna(subset=["synset"]).drop_duplicates("path")
r["label"] = r.synset.map(idx).astype(int)
r["class"] = r.label.map(lambda i: info.index_to_description(i).split(",")[0])
sub = r.sample(N_IMG, random_state=0).reset_index(drop=True)
display(sub[["path", "synset", "label", "class"]].head(4).assign(path=lambda d: d.path.str[-40:]))
print(f"{len(r)} labelled photos, {r.label.nunique()} classes; using {len(sub)}")


def load(path, size=224):
    im = I.load_rgb(path); h, w = im.shape[:2]; s = min(h, w)
    im = Image.fromarray(im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]).resize((size, size), Image.BICUBIC)
    return np.asarray(im)


X = torch.from_numpy(np.stack([load(p) for p in sub.path])).permute(0, 3, 1, 2).float().div(255).to(DEV)
y = torch.tensor(sub.label.values, device=DEV)


class Wrapped(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.m = timm.create_model(name, pretrained=True).eval()
        cfg = self.m.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.m((x - self.mean) / self.std)


nets = {}
for n in MODELS:
    nets[SHORT[n]] = Wrapped(n).to(DEV)
    for p in nets[SHORT[n]].parameters():
        p.requires_grad_(False)


def predict(net, x, batch=50):
    with torch.no_grad():
        return torch.cat([net(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])


clean = pd.DataFrame([{"model": k, "clean top-1 accuracy": float((predict(v, X) == y).float().mean())} for k, v in nets.items()])
display(clean.round(3))

# %% [markdown]
# ## 1 · FGSM against ε
#
# One step: x' = clip(x + ε · sign(∇ₓ cross-entropy(model(x), true class)), 0, 1), rounded to whole grey levels as a saved image would be.
# The control moves every pixel by ±ε at random. Accuracy is on all images (clean errors included), so ε = 0 is the clean accuracy.

# %%
viz.pipeline_diagram([("photo x", "224 x 224"), ("model", "class scores"), ("loss", "cross-entropy\nof the true class"),
                      ("gradient", "d loss / d x"), ("one step", "x + eps * sign(grad)")], title="FGSM", width=2.4)
plt.savefig(OUT / "fgsm.png", dpi=120, bbox_inches="tight"); plt.show()


def grad(net, x, y, batch=25):
    gs = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].clone().requires_grad_(True)
        g, = torch.autograd.grad(torch.nn.functional.cross_entropy(net(xb), y[i:i + batch], reduction="sum"), xb)
        gs.append(g)
    return torch.cat(gs)


def fgsm(g, x, eps):
    return ((x + eps / 255 * g.sign()).clamp(0, 1) * 255).round() / 255


G = {k: grad(v, X, y) for k, v in nets.items()}
gen = torch.Generator().manual_seed(0)
R = (torch.randint(0, 2, X.shape, generator=gen).float() * 2 - 1).to(DEV)
rows = []
for k, v in nets.items():
    rows.append({"model": k, "eps": 0, "FGSM": float((predict(v, X) == y).float().mean()), "random ±eps": float((predict(v, X) == y).float().mean())})
    for eps in EPS:
        rows.append({"model": k, "eps": eps, "FGSM": float((predict(v, fgsm(G[k], X, eps)) == y).float().mean()),
                     "random ±eps": float((predict(v, fgsm(R, X, eps)) == y).float().mean())})
acc = pd.DataFrame(rows)
display(acc.pivot(index="eps", columns="model", values="FGSM").round(3))

fig, ax = plt.subplots(figsize=(7.5, 4))
for k, d in acc.groupby("model", sort=False):
    line, = ax.plot(d.eps, d.FGSM * 100, "o-", label=f"{k}: FGSM")
    ax.plot(d.eps, d["random ±eps"] * 100, ":", color=line.get_color(), label=f"{k}: random")
ax.set_xscale("symlog", linthresh=0.25); ax.set_xticks([0] + EPS, ["0"] + [str(e) for e in EPS])
ax.set_xlabel("eps (grey levels of 255)"); ax.set_ylabel("top-1 accuracy (%)"); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "accuracy.png", dpi=120); plt.show()

# %% [markdown]
# ## 2 · One example
#
# The first animal photo that ResNet-50 classifies correctly, before and after FGSM at ε = 2, with the top answer and its probability.

# %%
k0 = "ResNet-50"
ok = (predict(nets[k0], X) == y).cpu().numpy() & (sub.label.values < 398)
i = int(np.flatnonzero(ok)[0])
xa = fgsm(G[k0][i:i + 1], X[i:i + 1], 2)
fig, ax = plt.subplots(1, 3, figsize=(11, 4))
for a, img, ttl in [(ax[0], X[i:i + 1], "photo"), (ax[1], xa, "after FGSM, eps = 2")]:
    with torch.no_grad():
        p = nets[k0](img).softmax(1)[0]
    j = int(p.argmax())
    a.imshow(img[0].permute(1, 2, 0).cpu()); a.set_title(f"{ttl}\n{info.index_to_description(j).split(',')[0]} ({p[j]:.0%})"); a.axis("off")
ax[2].imshow((0.5 + (xa - X[i:i + 1])[0].permute(1, 2, 0).cpu().numpy() * 30).clip(0, 1)); ax[2].set_title("the change x 30"); ax[2].axis("off")
plt.tight_layout(); plt.savefig(OUT / "example.png", dpi=120); plt.show()

# %% [markdown]
# ## 3 · Transfer
#
# An FGSM image at ε = 4 made on one model (rows), classified by every model (columns). The diagonal is the white-box attack; off the diagonal, the attacker never touched the model.
# The paper's claim: adversarial examples often transfer, because different models learn similar linear functions.

# %%
tr = pd.DataFrame({src: {dst: float((predict(nets[dst], fgsm(G[src], X, 4)) == y).float().mean()) for dst in nets} for src in nets}).T
tr.index.name = "attack made on"; tr.columns.name = "accuracy of"
display(tr.round(3))

# %% [markdown]
# ## 4 · Is the network locally linear?
#
# If the model's loss were linear near x, the FGSM step would raise it by exactly ε · ‖∇ₓ loss‖₁ (the sum of the absolute gradient over all 150,528 inputs).
# Below: that first-order prediction against the real change of the loss, per image, for ResNet-50 and ViT-B/16. Points on the diagonal mean "linear"; below it, the linear model over-promises.

# %%
def loss_each(net, x, y, batch=50):
    with torch.no_grad():
        return torch.cat([torch.nn.functional.cross_entropy(net(x[i:i + batch]), y[i:i + batch], reduction="none") for i in range(0, len(x), batch)])


lin = []
for k in ["ResNet-50", "ViT-B/16"]:
    l0 = loss_each(nets[k], X, y); g1 = G[k].abs().flatten(1).sum(1)
    for eps in [0.25, 1, 4]:
        xe = (X + eps / 255 * G[k].sign()).clamp(0, 1)            # unrounded: the pure first-order question
        real = (loss_each(nets[k], xe, y) - l0).cpu().numpy(); pred = (eps / 255 * g1).cpu().numpy()
        lin.append({"model": k, "eps": eps, "median predicted rise": np.median(pred), "median real rise": np.median(real),
                    "median real / predicted": np.median(real / np.maximum(pred, 1e-9)), "_pred": pred, "_real": real})
lin_df = pd.DataFrame(lin)
display(lin_df.drop(columns=["_pred", "_real"]).round(3))
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for a, k in zip(ax, ["ResNet-50", "ViT-B/16"]):
    for row in lin_df[lin_df.model == k].to_dict("records"):
        a.scatter(row["_pred"], row["_real"], s=6, label=f"eps {row['eps']}")
    m = max(lin_df[lin_df.model == k]["_pred"].map(np.max).max(), 1e-3)
    a.plot([1e-3, m], [1e-3, m], "k:", lw=1); a.set_xscale("log"); a.set_yscale("symlog", linthresh=0.01)
    a.set_xlabel("predicted rise: eps * |grad|_1"); a.set_ylabel("real rise of the loss"); a.set_title(k); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "linearity.png", dpi=120); plt.show()

# %% [markdown]
# ## 5 · The dimension argument
#
# The paper's argument predicts: the more inputs, the larger ‖∇‖₁ (more small terms to add), so the smaller the ε that flips the answer.
# Convolutional networks accept any input size, so the same photos can be shown at 160, 224, 320 and 448 px. For each image and size we search the smallest FGSM ε (bisection, 8 steps, up to 16 grey levels) that changes the predicted class.
# Only images classified correctly at that size count. ViT-B/16 is left out: it needs 224 px.

# %%
def min_eps(net, x, y, hi=16.0, iters=8):
    g = grad(net, x, y).sign()
    lo_e = torch.zeros(len(x), device=DEV); hi_e = torch.full((len(x),), hi, device=DEV)
    flips_at_hi = predict(net, (x + hi / 255 * g).clamp(0, 1)) != y
    for _ in range(iters):
        mid = (lo_e + hi_e) / 2
        fl = predict(net, (x + mid.view(-1, 1, 1, 1) / 255 * g).clamp(0, 1)) != y
        hi_e = torch.where(fl, mid, hi_e); lo_e = torch.where(fl, lo_e, mid)
    return torch.where(flips_at_hi, hi_e, torch.full_like(hi_e, float("inf"))).cpu().numpy()


dim = []
for k in ["ResNet-50", "ConvNeXt-T", "EfficientNet-B0"]:
    for size in [160, 224, 320, 448]:
        Xs = torch.from_numpy(np.stack([load(p, size) for p in sub.path])).permute(0, 3, 1, 2).float().div(255).to(DEV)
        okk = predict(nets[k], Xs) == y
        e = min_eps(nets[k], Xs[okk], y[okk])
        g1 = grad(nets[k], Xs[okk][:50], y[okk][:50]).abs().flatten(1).sum(1)
        dim.append({"model": k, "size (px)": size, "inputs": 3 * size * size, "correct": int(okk.sum()),
                    "median eps to flip": float(np.median(e)), "median |grad|_1": float(g1.median())})
dim = pd.DataFrame(dim)
display(dim.round(3))
fig, ax = plt.subplots(figsize=(6.5, 4))
for k, d in dim.groupby("model", sort=False):
    ax.plot(d.inputs, d["median eps to flip"], "o-", label=k)
ax.set_xscale("log"); ax.set_xlabel("number of inputs (3 x size^2)"); ax.set_ylabel("median FGSM eps that flips (grey levels)")
ax.legend(); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(OUT / "dimension.png", dpi=120); plt.show()

# %% [markdown]
# ### 5b · The same argument where it holds exactly: a linear model
#
# A trained network shown a larger image is also at a different operating point (it was trained at one size), so section 5 mixes two effects.
# The paper's argument is about linear models, and for those it can be checked exactly: for a score w·x + b, the smallest L∞ change that flips the sign is |w·x + b| / ‖w‖₁.
# Task: CIFAR-10 airplane vs frog (10,000 training and 2,000 test images, the binary release, no pickle), a logistic regression on the raw pixels (C = 0.01), images resized from their native 32 px to 8 ... 128 px.
# Above 32 px the upscaling adds inputs but **no information**: if ε still falls, it is the count of inputs that does it.

# %%
from sklearn.linear_model import LogisticRegression

CIFAR = C.ROOT / "data/cifar10/cifar-10-batches-bin"


def read_cifar(f):
    a = np.fromfile(f, np.uint8).reshape(-1, 3073)
    return a[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), a[:, 0]


Xc, yc = map(np.concatenate, zip(*[read_cifar(CIFAR / f"data_batch_{i}.bin") for i in range(1, 6)]))
Xct, yct = read_cifar(CIFAR / "test_batch.bin")
keep, keep_t = np.isin(yc, [0, 6]), np.isin(yct, [0, 6])          # 0 airplane, 6 frog
Xc, yc, Xct, yct = Xc[keep], (yc[keep] == 6).astype(int), Xct[keep_t], (yct[keep_t] == 6).astype(int)


def resize_flat(X, s):
    return np.stack([np.asarray(Image.fromarray(x).resize((s, s), Image.BICUBIC)) for x in X]).reshape(len(X), -1).astype(np.float32) / 255


lin_rows = []
for size in [8, 16, 32, 64, 128]:
    P, Pt = resize_flat(Xc, size), resize_flat(Xct, size)
    lr_ = LogisticRegression(C=0.01, max_iter=2000).fit(P, yc)
    w, b = lr_.coef_[0], lr_.intercept_[0]
    m = Pt @ w + b
    right = (m > 0) == (yct == 1)
    lin_rows.append({"size (px)": size, "inputs n": P.shape[1], "test accuracy": right.mean(), "|w|_1": np.abs(w).sum(),
                     "median margin |w.x+b|": float(np.median(np.abs(m[right]))),
                     "median eps to flip (grey levels)": float(np.median(np.abs(m[right]) / np.abs(w).sum() * 255))})
lin_tab = pd.DataFrame(lin_rows)
display(lin_tab.round(3))
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.loglog(lin_tab["inputs n"], lin_tab["median eps to flip (grey levels)"], "o-", label="median eps to flip")
ax.loglog(lin_tab["inputs n"], lin_tab["|w|_1"].iloc[0] / lin_tab["|w|_1"] * lin_tab["median eps to flip (grey levels)"].iloc[0], ":", label="1 / |w|_1 (scaled)")
ax.axvline(3072, color="gray", ls="--", lw=1); ax.text(3200, ax.get_ylim()[0] * 1.2, "native 32 px", fontsize=8)
ax.set_xlabel("number of inputs n"); ax.set_ylabel("grey levels"); ax.legend(); ax.grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig(OUT / "linear_dimension.png", dpi=120); plt.show()

# %% [markdown]
# ## 6 · Lessons
#
# Full run (2026-11-21): 500 ImageNet training photos, four timm models (clean top-1 0.90-0.94).
#
# 1. **One step is enough.** FGSM at ε = 1 grey level drops top-1 accuracy from 0.92 to 0.33 (ResNet-50), 0.94 to 0.44 (ConvNeXt-T), 0.91 to 0.24 (EfficientNet-B0) and 0.90 to 0.54 (ViT-B/16). Random ±1 noise: no change (0.90-0.93).
#    ε = 0.25 changes nothing at all: rounded to whole grey levels, no pixel moves. It is a free control.
# 2. **More ε does not help FGSM much.** Accuracy at ε = 8 (0.14-0.41) is close to ε = 2 (0.17-0.47). One linear step overshoots where the loss surface bends; the iterated attacks of attacks 01-04 reach 100%.
# 3. **Transfer is partial.** An ε = 4 FGSM image made on one model leaves the others at 0.69-0.88 (clean 0.90-0.94); on its own model, 0.13-0.43. The ViT is the hardest to reach from a CNN (0.81-0.82) and its own attack transfers least (0.77-0.82).
# 4. **"Too linear" is true for the ViT, not for ResNet-50.** For ViT-B/16 the real rise of the loss is 0.22-0.66 of the first-order prediction ε · ‖∇‖₁: the linear model over-promises a little, as the paper argues.
#    For ResNet-50 (timm's `a1` recipe, trained with a binary cross-entropy loss) the real rise is 12-34 times the prediction: its gradient at the clean image is nearly zero (median ‖∇‖₁ 0.002 at 160 px) because it is extremely confident, yet one step away the loss rises steeply. A tiny gradient here hides the slope, it does not mean robustness.
# 5. **The dimension argument, exactly.** On a linear model (CIFAR-10 airplane vs frog, raw pixels), the median ε to flip falls from 20.6 grey levels at 8 px (192 inputs) to 9.3 at 32 px and 3.0 at 128 px (49,152 inputs), while accuracy stays at 0.89-0.91 and the margin hardly moves (2.1 to 3.4). ‖w‖₁ grows about as √n.
#    Above 32 px the images are only upscaled, so no information is added: more inputs alone make the model easier to fool, exactly as Goodfellow et al. argue.
# 6. **On trained networks the size test is muddled.** Shown the same photos at 160-448 px, the ε needed does not fall steadily (ConvNeXt-T: 0.78, 1.13, 1.44, 0.53): a network trained at 224 px is at a different operating point at every size. The clean test is the linear one.
#
# **Measured on** one seed, 500 photos the models were trained on (clean accuracy is optimistic), one class pair for CIFAR.
#
# The cell below prints this run's numbers.

# %%
print(clean.round(3).to_string(index=False))
print(acc.pivot(index="eps", columns="model", values="FGSM").round(3).to_string())
print(acc.pivot(index="eps", columns="model", values="random ±eps").round(3).to_string())
print(tr.round(3).to_string())
print(lin_df.drop(columns=["_pred", "_real"]).round(3).to_string(index=False))
print(dim.round(3).to_string(index=False))
print(lin_tab.round(3).to_string(index=False))
