# %% [markdown]
# # DFDC 02 · A miniature 1st-place pipeline, and what each trick is worth
#
# **The plan.** Rebuild the winner's recipe at a size a laptop can train, on the 400 labelled videos, and *measure* the lessons from notebook 01 instead of quoting them:
#
# | section | lesson tested | how |
# |---|---|---|
# | 1 | leakage inflates scores | the same model under three splits: random frames, random videos, grouped by original |
# | 2 | hiding face parts helps | fine-tune EfficientNet-B0 with and without landmark blackout |
# | 3 | aggregation matters for log loss | six frame→video rules on the same frame scores |
# | 4 | does the model look at the manipulation? | Grad-CAM compared with the true swap region (fake − original) |
#
# **Scaled down on purpose.** The winner trained EfficientNet-B7 at 380 px on 119,000 videos for days on 4 GPUs. We train B0 at 224 px on 400 videos for minutes.
# So absolute scores will be far worse; the *differences* between arms are the point. With only 400 videos (77 real), differences smaller than the CIs mean nothing.
#
# **Data.** 16 face crops per video (every second of the 32 extracted in notebook 01), the largest face per frame, 30% margin.
# Labels: 1 = fake. Groups: a fake shares its group with its original (notebook 01, section 0).

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
EPOCHS = 1 if QUICK else 3
N_FOLDS = 5
N_BOOT = 300 if QUICK else 2000
SIZE = 224

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from IPython.display import Image, display
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from pvd import config as C, dfdc as D, stats as ST, viz
C.seed_everything()
DEV = C.get_device()
OUT = C.OUTPUTS / "dfdc02"; OUT.mkdir(parents=True, exist_ok=True)
DIAG = C.ROOT / "dfdc" / "docs" / "diagrams"

meta = D.load_meta()
if QUICK:
    meta = pd.concat([meta[meta.label == 0].head(30), meta[meta.label == 1].head(90)]).reset_index(drop=True)
import cv2
X, LM, VID = [], [], []
for i, r in enumerate(tqdm(meta.itertuples(), total=len(meta), desc="crops")):
    d = D.cached_faces(r.name, r.path)
    c, lm = d["crops"][::2], d["landmarks"][::2]
    X += [cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for x in c]
    LM += [l * SIZE / 380 for l in lm]
    VID += [i] * len(c)
X, LM, VID = np.stack(X), np.stack(LM), np.array(VID)
yv = meta.label.to_numpy(); gv = meta.group.to_numpy()
yf, gf = yv[VID], gv[VID]
print(f"{len(meta)} videos, {len(X)} face crops ({len(X) / len(meta):.1f} per video), {yv.mean():.0%} fake")

def video_scores(p_frame, vids):
    """Mean of the frame scores of each video (the simplest rule; section 3 compares others)."""
    s = pd.Series(p_frame).groupby(vids).mean()
    return s.index.to_numpy(), s.to_numpy()

def report(name, p_video, idx=None):
    idx = np.arange(len(meta)) if idx is None else idx
    y, g = yv[idx], gv[idx]
    a, lo, hi = ST.bootstrap_ci(ST.auc, y, p_video, g, N_BOOT)
    return {"setting": name, "AUC": a, "AUC lo": lo, "AUC hi": hi, "log loss": D.log_loss(y, np.clip(p_video, 0.01, 0.99))}

# %% [markdown]
# ## 1 · Three splits, one model: how much does leakage inflate the score?
#
# The model here is deliberately simple so that only the split changes: a **frozen** ImageNet EfficientNet-B0 turns each face crop into 1,280 numbers, and a logistic regression reads them.
# A video's score is the mean of its frames' scores.

# %%
display(Image(filename=str(DIAG / "leakage.png")))

# %%
enc = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1").eval().to(DEV)
enc.classifier = torch.nn.Identity()
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def to_tensor(batch):
    return ((torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD)
F = []
with torch.inference_mode():
    for i in tqdm(range(0, len(X), 64), desc="B0 features"):
        F.append(enc(to_tensor(X[i:i + 64]).to(DEV)).float().cpu().numpy())
F = np.concatenate(F)

def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))

def run_split(kind):
    p = np.full(len(X), np.nan)
    if kind == "1 · random frames":
        it = KFold(N_FOLDS, shuffle=True, random_state=0).split(X)
    elif kind == "2 · random videos":
        vf = KFold(N_FOLDS, shuffle=True, random_state=0).split(np.arange(len(meta)))
        it = ((np.flatnonzero(~np.isin(VID, te)), np.flatnonzero(np.isin(VID, te))) for _, te in vf)
    else:
        it = GroupKFold(N_FOLDS).split(X, yf, gf)
    for tr, te in it:
        p[te] = probe().fit(F[tr], yf[tr]).predict_proba(F[te])[:, 1]
    v, s = video_scores(p, VID)
    return report(kind, s, v)

leak = pd.DataFrame([run_split(k) for k in ["1 · random frames", "2 · random videos", "3 · grouped by original"]])
display(leak.round(3))
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.errorbar(leak.AUC, np.arange(3), xerr=[leak.AUC - leak["AUC lo"], leak["AUC hi"] - leak.AUC], fmt="o", capsize=4, color="k")
ax.set_yticks(np.arange(3), leak.setting); ax.invert_yaxis(); ax.axvline(0.5, color="r", ls=":")
ax.set(xlabel="video AUC (95% CI, bootstrap over originals)", title="same model, same data, three splits"); plt.tight_layout(); plt.show()

# %% [markdown]
# **How to read it.** The random-frame split lets the model see other frames of the very video it is tested on. The random-video split lets it see the original of a test fake (same actor, room and light).
# Only the grouped split asks the real question: *is this unseen video manipulated?* Whatever the grouped row shows is the honest number; the gap above it is leakage.
#
# This is also the mistake in the public UCF-Crime notebook we looked at for the main project (it split by frame).

# %% [markdown]
# ## 2 · Fine-tuning, with and without landmark blackout
#
# Now the network itself learns (all layers of B0, ImageNet start), with the 1st-place training habits that fit a laptop:
# * labels smoothed to [0.01, 0.99];
# * real crops oversampled to balance the 81% fakes;
# * flips and brightness/contrast jitter;
# * **arm B only:** with probability 0.7, black out the eyes, else the mouth, else the nose (1st-place rule, using the 5 landmarks).
#
# Grouped 5-fold CV (split by original), so every score comes from a model that never saw that video, its original, or any fake made from it.

# %%
display(viz.gif(np.stack([D.random_blackout(X[k], LM[k], np.random.default_rng(k), p=1.0) for k in range(0, 16 * 12, 16)]),
                OUT / "blackout_examples.gif", fps=2, width=224))

# %%
def make_model():
    m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")
    m.classifier = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(1280, 1))
    return m.to(DEV)

def augment(xb, lmb, rng, blackout):
    out = []
    for x, lm in zip(xb, lmb):
        if blackout:
            x = D.random_blackout(x, lm, rng)
        if rng.random() < 0.5:
            x = x[:, ::-1]
        a, b = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
        out.append(np.clip(x.astype(np.float32) * a + b, 0, 255).astype(np.uint8))
    return np.stack(out)

def train_fold(tr, blackout, seed=0):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    m = make_model(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    w = np.where(yf[tr] == 0, (yf[tr] == 1).sum() / max(1, (yf[tr] == 0).sum()), 1.0)      # oversample real
    steps = EPOCHS * len(tr) // 32
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps)
    m.train()
    for _ in range(steps):
        b = rng.choice(tr, 32, p=w / w.sum())
        xb = to_tensor(augment(X[b], LM[b], rng, blackout)).to(DEV)
        yb = torch.tensor(np.clip(yf[b], 0.01, 0.99), dtype=torch.float32, device=DEV)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(xb)[:, 0], yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m.eval()

def predict(m, idx):
    out = []
    with torch.inference_mode():
        for i in range(0, len(idx), 64):
            out.append(torch.sigmoid(m(to_tensor(X[idx[i:i + 64]]).to(DEV))[:, 0]).float().cpu().numpy())
    return np.concatenate(out)

folds = list(GroupKFold(N_FOLDS).split(X, yf, gf))
OOF, MODELS, rows = {}, {}, []
for arm, bo in [("A · plain", False), ("B · + landmark blackout", True)]:
    p = np.full(len(X), np.nan)
    for k, (tr, te) in enumerate(tqdm(folds, desc=arm)):
        m = train_fold(tr, bo, seed=k)
        p[te] = predict(m, te)
        MODELS[(arm, k)] = {n: t.detach().cpu() for n, t in m.state_dict().items()}
    OOF[arm] = p
    v, s = video_scores(p, VID)
    rows.append(report(arm, s, v))
ft = pd.DataFrame(rows)
display(pd.concat([leak.iloc[[2]].assign(setting="frozen B0 + logistic (section 1, grouped)"), ft]).round(3).reset_index(drop=True))

# %% [markdown]
# **How to read it.** The frozen row is a reference: the same grouped split, no fine-tuning.
# Fine-tuning should beat it if 400 videos are enough to learn anything about face swaps. Blackout should help if the plain model leans on one easy cue.
# With 77 real videos the CIs are wide; if B's CI overlaps A's, this experiment cannot tell them apart, and that is the honest result at this size.
# The winner had 119,000 videos; tricks that fight over-fitting usually show their value only with enough data to over-fit *to*.

# %% [markdown]
# ## 3 · From 16 frame scores to one video score
#
# The same out-of-fold frame scores (arm B), six ways to combine them. Simple example: a fake whose swap fails in only 5 of 16 frames.
# The mean dilutes those 5 frames; "max" trusts the single worst frame; the 1st-place rule averages only the confident frames when there are enough of them.

# %%
toy = np.r_[np.full(11, 0.35), np.full(5, 0.95)]
display(pd.DataFrame({k: [f(toy)] for k, f in D.AGGREGATORS.items()}, index=["toy video: 11 frames at 0.35, 5 at 0.95"]).round(3))
best = "B · + landmark blackout"
rows = []
for k, f in D.AGGREGATORS.items():
    s = pd.Series(OOF[best]).groupby(VID).apply(lambda q: f(q.to_numpy()))
    r = report(k, s.to_numpy(), s.index.to_numpy())
    r["log loss, no clip"] = D.log_loss(yv[s.index], s.to_numpy())
    rows.append(r)
agg = pd.DataFrame(rows)
display(agg.round(4))
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.barh(agg.setting, agg["log loss"], color="#4a5568"); ax.axvline(np.log(2), ls=":", color="r")
ax.set(xlabel="video log loss (clipped to [0.01, 0.99]); red = always 0.5", title="aggregation rules on identical frame scores"); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** AUC barely moves between rules (they mostly preserve the ranking); log loss moves more, because the rules change how *confident* the video score is.
# That is why the winners tuned aggregation against log loss, and why a rule tuned on the public leaderboard can hurt on a new distribution.

# %% [markdown]
# ## 4 · Is the model looking at the swap?
#
# For the 58 fakes whose original is in the sample, we know exactly which pixels were changed: |fake − original| inside the face crop (both cropped with the original's face box, as the 1st-place solution did).
# **Test:** what share of the Grad-CAM heat falls on the 20% most-changed pixels? A model that ignores the swap scores about 20% (the area share). Higher is better.
# **Sanity check (Adebayo et al. 2018):** the same CAM with the last layer's weights randomised. If the map barely changes, it shows the architecture, not what the model learned.

# %%
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

pairs = meta[(meta.label == 1) & meta.original_in_sample].reset_index(drop=True)
vid_index = {n: i for i, n in enumerate(meta.name)}
fold_of_video = {}
for k, (_, te) in enumerate(folds):
    for v in np.unique(VID[te]):
        fold_of_video[v] = k

class Logit(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        return self.m(x)

res, shown = [], 0
for r in tqdm(pairs.itertuples(), total=len(pairs), desc="CAM vs swap"):
    fr_f, _ = D.read_frames(r.path, 4); fr_o, _ = D.read_frames(D.VIDEOS / r.original, 4)
    k = fold_of_video[vid_index[r.name]]
    m = make_model(); m.load_state_dict(MODELS[(best, k)]); m.eval()
    mr = make_model(); mr.load_state_dict(MODELS[(best, k)]); torch.nn.init.normal_(mr.classifier[1].weight, std=0.01); mr.eval()
    for a, b in zip(fr_f[1:3], fr_o[1:3]):
        faces = D.detect(b)
        if not len(faces) or a.shape != b.shape:
            continue
        cf, _ = D.crop(a, faces[0], SIZE); co, _ = D.crop(b, faces[0], SIZE)
        diff = np.abs(cf.astype(int) - co.astype(int)).sum(-1).astype(float)
        region = diff >= np.quantile(diff, 0.8)
        x = to_tensor(cf[None]).to(DEV)
        cams = []
        for model in (m, mr):
            with GradCAM(model=Logit(model), target_layers=[model.features[-1]]) as cam:
                cams.append(cam(input_tensor=x, targets=[BinaryClassifierOutputTarget(1)])[0])
        share = [float(c[region].sum() / (c.sum() + 1e-9)) for c in cams]
        res.append({"video": r.name, "CAM share on swap": share[0], "random-weights CAM share": share[1],
                    "corr(CAM, random CAM)": float(np.corrcoef(cams[0].ravel(), cams[1].ravel())[0, 1])})
        if shown < 4:
            fig, axs = plt.subplots(1, 4, figsize=(12, 3))
            axs[0].imshow(co); axs[0].set_title("original")
            axs[1].imshow(cf); axs[1].set_title("fake")
            axs[2].imshow(diff, cmap="magma"); axs[2].set_title("|fake − original| = the swap")
            axs[3].imshow(cf); axs[3].imshow(cams[0], cmap="jet", alpha=0.45); axs[3].set_title(f"Grad-CAM: {share[0]:.0%} on swap")
            for q in axs: q.axis("off")
            plt.tight_layout(); plt.show(); shown += 1
cam_df = pd.DataFrame(res)
print(f"{len(cam_df)} fake frames: CAM share on the 20% most-changed pixels: median {cam_df['CAM share on swap'].median():.0%} "
      f"(no attention to the swap = 20%); random-weights CAM: {cam_df['random-weights CAM share'].median():.0%}; "
      f"median corr(CAM, random CAM) = {cam_df['corr(CAM, random CAM)'].median():.2f}")

# %% [markdown]
# **How to read it.** If the trained model's share is clearly above 20% and above the random-weights share, Grad-CAM is pointing at the manipulated pixels.
# If it sits near 20%, the model is using something else (the face's identity, the compression, the background inside the crop), even if its AUC looks fine.
# A saliency map is only evidence when it passes both checks; most published deepfake heatmaps run neither.

# %% [markdown]
# ## 5 · Results in one place

# %%
summary = pd.concat([leak, ft, agg.assign(setting="aggregation: " + agg.setting)])[["setting", "AUC", "AUC lo", "AUC hi", "log loss"]]
display(summary.round(3).reset_index(drop=True))
summary.to_csv(OUT / "summary.csv", index=False); cam_df.to_csv(OUT / "cam_vs_swap.csv", index=False)

# %% [markdown]
# ## Caveats
#
# * 400 videos, 77 real, 244 groups. The winner had 300× more data; tricks that fight over-fitting may need that scale to show their value.
# * We detect faces in each video separately. The winners cropped fakes with the original's boxes, so a fake and its original were cropped identically.
# * One seed per fold. Differences inside the CIs are noise.
# * B0 at 224 px, 3 epochs. Absolute scores say nothing about what B7 at 380 px can do; notebook 03 runs the real winner model.
