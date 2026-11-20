# %% [markdown]
# # 04 · Conventional baselines and explainability
#
# **The question.**
# How do the physics features compare with what a standard detector does: a frozen image or video encoder with a linear probe?
# And what do the usual saliency methods show on our clips?
#
# **Three baselines, all frozen encoders with a logistic probe, same leave-one-generator-out folds as notebook 03:**
#
# | baseline | input | source |
# |---|---|---|
# | DINOv2-S frame probe | mean CLS embedding of the 14 common-view frames | conventional baseline (GenD-style, without LayerNorm tuning) |
# | ReStraV trajectory geometry | step lengths and turning angles of the DINOv2 CLS trajectory over time | Interno et al., arXiv 2507.00583 (see `docs/papers.md`) |
# | V-JEPA 2 frozen probe | mean-pooled V-JEPA 2 encoder tokens of the clip | ceiling for "surprise" from the same encoder |
#
# **Explainability methods**, with when to trust them:
#
# | method | what it shows | trust it when |
# |---|---|---|
# | Grad-CAM (ViT, last block) | patches whose activations push the probe's logit | the map changes when the probe weights are randomised (sanity check below) |
# | attention rollout | where CLS attention flows through all layers | you want *what the encoder looks at*, independent of the probe; it is class-agnostic |
# | patch-PCA | the 3 main directions of patch features as RGB | you want to see what the encoder groups together |
# | JEPA surprise maps (02) | where the model's prediction failed | always labelled "prediction error", never "manipulation" |
# | flow-physics maps (01) | vorticity, advection residual per pixel | the flow estimate itself is trustworthy there |

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_BOOT = 300 if QUICK else 2000
DINO = "facebook/dinov2-small"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModel

from pvd import config as C, data, features as FT, jepa_surprise as J, stats as ST, viz
C.seed_everything()
DEV = C.get_device()
OUT = C.OUTPUTS / "04"; OUT.mkdir(parents=True, exist_ok=True)

# %%
viz.pipeline_diagram([("14 frames", "common view"), ("frozen encoder", "DINOv2-S per frame\nor V-JEPA 2 clip"),
                      ("features", "mean CLS · trajectory\ngeometry · pooled tokens"), ("logistic probe", "grouped CV"),
                      ("explain", "Grad-CAM · rollout ·\npatch-PCA")], title="Notebook 04")
plt.show()

# %% [markdown]
# ## 1 · Embeddings (cached)

# %%
proc = AutoImageProcessor.from_pretrained(DINO)
dino = AutoModel.from_pretrained(DINO, attn_implementation="eager").eval().to(DEV)
df = data.load_manifest(quick=QUICK, n_quick=12)

def dino_tokens(frames):
    x = proc(images=list(frames), return_tensors="pt")["pixel_values"].to(DEV)
    with torch.inference_mode():
        return dino(pixel_values=x).last_hidden_state.float().cpu().numpy()   # T, 1+P, D

def cached(name, row, fn):
    f = C.CACHE / "emb" / name / f"{row.clip_id}.npy"
    if f.exists():
        return np.load(f)
    v = fn(row); f.parent.mkdir(parents=True, exist_ok=True); np.save(f, v); return v

def dino_cls(row):
    fr, _ = FT.view_frames(row, FT.COMMON)
    return dino_tokens(fr)[:, 0]

vj = J.load_model("vitg", DEV)
def vjepa_pool(row):
    fr = J._view_frames(row, FT.COMMON)[:12]
    x = J.preprocess(fr, vj.config.crop_size).to(DEV, next(vj.parameters()).dtype).unsqueeze(0)
    with torch.inference_mode():
        return vj.encoder(pixel_values_videos=x).last_hidden_state.float().mean(1)[0].cpu().numpy()

CLS = {r.clip_id: cached("dino_cls", r, dino_cls) for _, r in tqdm(df.iterrows(), total=len(df), desc="dino")}
VJ = {r.clip_id: cached("vjepa_pool", r, vjepa_pool) for _, r in tqdm(df.iterrows(), total=len(df), desc="vjepa")}

# %% [markdown]
# ## 2 · ReStraV: the geometry of the embedding trajectory
#
# Each frame is a point in DINOv2 space; the clip is a path through it.
# ReStraV's observation: real video moves along straighter, more regular paths than generated video.
# Features: step length (mean, SD, max) and turning angle between consecutive steps (mean, SD, max).
# Simple example first: a straight path, a jittery path, and the same straight path reversed in time.

# %%
def restrav(z):
    d = np.diff(z, axis=0)
    step = np.linalg.norm(d, axis=1)
    cos = (d[1:] * d[:-1]).sum(1) / (step[1:] * step[:-1] + 1e-9)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return {"step_mean": step.mean(), "step_sd": step.std(), "step_max": step.max(),
            "turn_mean": ang.mean(), "turn_sd": ang.std(), "turn_max": ang.max()}

rng = np.random.default_rng(0)
line = np.outer(np.arange(14), rng.normal(size=8))
jitter = line + rng.normal(0, 0.6, line.shape)
toy = pd.DataFrame({"straight": restrav(line), "jittery": restrav(jitter), "straight, reversed": restrav(line[::-1])}).T
display(toy.round(2))
print("Turning angles are identical forwards and backwards: trajectory geometry is blind to the arrow of time (ReStraV notes this).")

# %%
RS = pd.DataFrame([{"clip_id": k} | restrav(v) for k, v in CLS.items()])
tab = df.merge(RS, on="clip_id")
y = (tab.label == "fake").astype(int).to_numpy(); groups = tab.group.to_numpy()
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for a, f in zip(ax, ["step_mean", "turn_mean", "turn_max"]):
    viz.real_vs_fake(tab, f, a)
plt.tight_layout(); plt.show()
# PCA of a few trajectories
from sklearn.decomposition import PCA
allz = np.concatenate([CLS[c] for c in tab.clip_id])
pca = PCA(2).fit(allz)
fig, ax = plt.subplots(figsize=(6, 5))
for _, r in tab.sample(frac=1, random_state=1).groupby("label").head(6).iterrows():
    p = pca.transform(CLS[r.clip_id]); c = viz.REAL_C if r.label == "real" else viz.FAKE_C
    ax.plot(p[:, 0], p[:, 1], "-o", ms=2.5, color=c, alpha=0.8); ax.plot(*p[0], "s", color=c)
ax.set(title="DINOv2 CLS trajectories (PCA), square = first frame", xlabel="PC1", ylabel="PC2"); plt.show()

# %% [markdown]
# ## 3 · Probes and AUC, same folds as notebook 03

# %%
cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=C.SEED)
folds = list(cv.split(tab, y, groups))
def probe(): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
def oof(X):
    p = np.full(len(X), np.nan)
    for tr, te in folds:
        p[te] = probe().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p
SETS = {"DINOv2-S mean CLS": np.stack([CLS[c].mean(0) for c in tab.clip_id]),
        "ReStraV geometry": tab[list(restrav(line))].to_numpy(float),
        "V-JEPA 2 pooled tokens": np.stack([VJ[c] for c in tab.clip_id])}
rows = []
for k, X in SETS.items():
    a, lo, hi = ST.bootstrap_ci(ST.auc, y, oof(X), groups, N_BOOT)
    rows.append({"features": k, "auc": a, "lo": lo, "hi": hi, "dim": X.shape[1]})
base = pd.DataFrame(rows)
p03 = C.OUTPUTS / "03" / "cv_auc.csv"
if p03.exists():
    base = pd.concat([base, pd.read_csv(p03).query("model == 'logreg'")[["features", "auc", "lo", "hi", "n_feat"]].rename(columns={"n_feat": "dim"})])
display(base.round(3).reset_index(drop=True))
base.to_csv(OUT / "baseline_auc.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 0.4 * len(base) + 1))
b = base.reset_index(drop=True)
ax.errorbar(b.auc, np.arange(len(b)), xerr=[b.auc - b.lo, b.hi - b.auc], fmt="o", capsize=3, color="k")
ax.set_yticks(np.arange(len(b)), b.features); ax.axvline(0.5, color="r", ls=":"); ax.set_xlabel("OOF AUC (leave-one-generator-out)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4 · Explainability on single frames
#
# The DINOv2 probe is linear on the mean CLS embedding, so the logit of one frame is `w · CLS(frame) + b`.
# We wrap encoder + probe as one torch module and explain that per-frame logit.

# %%
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import RawScoresOutputTarget

X = SETS["DINOv2-S mean CLS"]
full = probe().fit(X, y)
sc, lr = full[1], full[-1]
w = torch.tensor(lr.coef_[0] / sc.scale_, dtype=torch.float32)
b0 = float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())

class Probe(torch.nn.Module):
    def __init__(self, w, b):
        super().__init__(); self.w, self.b = torch.nn.Parameter(w.clone()), b
    def forward(self, x):
        h = dino(pixel_values=x).last_hidden_state[:, 0]
        return (h @ self.w.to(h.device) + self.b)[:, None]

def reshape_vit(t, n=16):
    t = t[:, 1:, :]; s = int(np.sqrt(t.shape[1]))
    return t.reshape(t.shape[0], s, s, t.shape[2]).permute(0, 3, 1, 2)

def gradcam(model, img):
    x = proc(images=[img], return_tensors="pt")["pixel_values"].to(DEV)
    cam = GradCAM(model=model, target_layers=[dino.encoder.layer[-1].norm1], reshape_transform=reshape_vit)
    return cam(input_tensor=x, targets=[RawScoresOutputTarget()])[0], x

def rollout(img, discard=0.0):
    x = proc(images=[img], return_tensors="pt")["pixel_values"].to(DEV)
    with torch.no_grad():
        att = dino(pixel_values=x, output_attentions=True).attentions
    R = torch.eye(att[0].shape[-1], device=DEV)
    for a in att:
        a = a.mean(1)[0]
        a = a + torch.eye(a.shape[-1], device=DEV); a = a / a.sum(-1, keepdim=True)
        R = a @ R
    m = R[0, 1:]; s = int(np.sqrt(m.numel()))
    return m.reshape(s, s).cpu().numpy()

def patch_pca(img):
    x = proc(images=[img], return_tensors="pt")["pixel_values"].to(DEV)
    with torch.no_grad():
        t = dino(pixel_values=x).last_hidden_state[0, 1:].float().cpu().numpy()
    p = PCA(3).fit_transform(t); s = int(np.sqrt(len(p)))
    p = (p - p.min(0)) / (np.ptp(p, 0) + 1e-9)
    return p.reshape(s, s, 3)

def show_row(img, title):
    import cv2
    m = Probe(w, b0).to(DEV)
    cam, x = gradcam(m, img)
    rand = Probe(w[torch.randperm(len(w))], b0).to(DEV)       # sanity check: random probe weights
    cam_r, _ = gradcam(rand, img)
    with torch.no_grad():
        logit = m(x).item()
    crop = (x[0].permute(1, 2, 0).cpu().numpy() * np.array(proc.image_std) + np.array(proc.image_mean)).clip(0, 1)
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.4))
    ax[0].imshow(crop); ax[0].set_title(f"{title}\nframe logit {logit:+.2f} (→ fake)", fontsize=8)
    ax[1].imshow(crop); ax[1].imshow(cv2.resize(cam, crop.shape[:2][::-1]), cmap="jet", alpha=0.45); ax[1].set_title("Grad-CAM (probe)")
    ax[2].imshow(crop); ax[2].imshow(cv2.resize(cam_r, crop.shape[:2][::-1]), cmap="jet", alpha=0.45); ax[2].set_title("Grad-CAM, RANDOM probe\n(sanity check)")
    ax[3].imshow(crop); ax[3].imshow(cv2.resize(rollout(img), crop.shape[:2][::-1]), cmap="inferno", alpha=0.55); ax[3].set_title("attention rollout\n(class-agnostic)")
    ax[4].imshow(patch_pca(img)); ax[4].set_title("patch-PCA (RGB = PC1-3)")
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.show()
    return float(np.corrcoef(cam.ravel(), cam_r.ravel())[0, 1])

corrs = []
for (lab, cat), d in tab.groupby(["label", "category"]):
    r = d.iloc[0]
    fr, _ = FT.view_frames(r, FT.COMMON)
    corrs.append({"clip": f"{lab}/{cat}", "corr(real probe CAM, random probe CAM)": show_row(fr[len(fr) // 2], f"{lab} · {r.generator} · {cat}")})
display(pd.DataFrame(corrs).round(2))

# %% [markdown]
# **Reading the sanity check.**
# If the Grad-CAM map with *random* probe weights looks like the real one (correlation near 1), the map shows the encoder's generic
# feature energy, not the probe's decision, and should not be read as an explanation (Adebayo et al. 2018, "Sanity checks for saliency maps").
#
# ## 5 · Comparison with the JEPA surprise map (same clip)

# %%
r = tab[tab.label == "fake"].iloc[0]
fr = J._view_frames(r, FT.COMMON)
sres = J.surprise_for_frames(fr, J.SurpriseCfg("vitg", 8, 4, 2))
t = int(sres["t"][0])
top, left, h, wd = J.crop_box(*fr.shape[1:3])
m = Probe(w, b0).to(DEV)
cam, x = gradcam(m, fr[t])
import cv2
crop = fr[t, top:top + h, left:left + wd]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
ax[0].imshow(crop); ax[0].set_title(f"{r.generator}: {str(r.caption)[:40]}", fontsize=8)
ax[1].imshow(viz.overlay_heat(crop[None], sres["maps"][0, :1], label="")[0]); ax[1].set_title("JEPA prediction error")
ax[2].imshow(crop); ax[2].imshow(cv2.resize(cam, crop.shape[:2][::-1]), cmap="jet", alpha=0.45); ax[2].set_title("Grad-CAM of DINOv2 probe")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Caveats
#
# * **A frozen-encoder probe can learn format, not physics.** Compare its AUC with the nuisance-only row from notebook 03.
# * **Grad-CAM on ViTs is fragile.** Trust a map only where the randomisation check shows it depends on the probe.
# * **Attention rollout is class-agnostic.** It says where the encoder looks, not why the probe decides.
# * **No LayerNorm tuning (GenD) was done.** That would need training passes through the encoder, beyond this exploratory scope.
