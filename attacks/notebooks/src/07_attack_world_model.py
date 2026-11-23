# %% [markdown]
# # Attacks 07 · Can a world model be fooled too? V-JEPA and the physics features
#
# **The question.** Attacks 01-06 fooled image classifiers. The main project's best video detector is different: a linear probe on **V-JEPA 2**, a video "world model" trained to predict what happens next, which caught generators it never saw (Sora, Kling).
# Is it any harder to attack? And the hand-built **flow-physics** features (optical flow → vorticity, divergence, advection, gravity statistics): no gradient flows through them in our code. Does an attack on V-JEPA move them at all?
#
# **Prediction (written before the run).** V-JEPA falls at a similar ε to the image models: it is a vision transformer and the probe is linear, so the whole path is differentiable. The physics features move little, because a ±ε change per pixel hardly changes the measured motion.
#
# | section | question |
# |---|---|
# | 0 | Data: the 12 SVD-XT fakes of notebook 06 and their real twins; the probes, trained without those scenes |
# | 1 | PGD through V-JEPA 2 (ViT-g) on the stored frames |
# | 2 | The attacked clips scored by V-JEPA and by flow physics (which the attack never saw) |
# | 3 | Controls: random noise of the same size; do the recomputed physics features of the clean clip match the cached ones? |
# | 4 | Lessons |
#
# **Data rules.** Physics-IQ shows objects on a table, no people. One attacked frame is shown next to its original.
# **Threat model.** White box for V-JEPA: the attacker has the encoder (public) and the probe. The physics probe is not attacked.

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_CLIPS = 3 if QUICK else 8
EPS = [2, 8]                                  # grey levels of 255 (a backward pass through ViT-g costs ~5 min per clip and budget)
STEPS = 10
N_FRAMES = 14                                 # the COMMON view: 14 frames at 8 fps; V-JEPA reads the first 12

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from IPython.display import display
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import config as C, data, embed as E, features as FT, flow as FL, masks as MK, physics as P, viz
from pvd import jepa_surprise as J
C.seed_everything()
OUT = C.OUTPUTS / "attacks07"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()

# %% [markdown]
# ## 0 · Data and probes
#
# As in notebook 06: the 12 SVD-XT clips continue the first frame of 12 Physics-IQ scenes; every clip of those scenes is removed from training.
# Two probes (logistic regression, C = 0.1, as in 05/06) on the remaining manifest: one on V-JEPA 2 pooled tokens, one on the 19 flow-physics features.
#
# | column | meaning |
# |---|---|
# | clip_id | the clip |
# | label | real / fake |
# | pair_id | links a fake to its scene |
# | P(fake) V-JEPA, P(fake) physics | the two probes' scores |

# %%
man = data.load_manifest(quick=False)
fake = man[man.source == "self_generated"].reset_index(drop=True)
held = set(fake.group)
real = man[(man.source == "physics_iq") & man.group.isin(held) & (man.perspective == "center")].reset_index(drop=True)
train = man[(man.source != "self_generated") & ~man.group.isin(held)].reset_index(drop=True)
y_tr = (train.label == "fake").astype(int).values

VJ = {r["clip_id"]: E.vjepa_pool(pd.Series(r)) for r in pd.concat([train, real, fake]).to_dict("records")}
phys = FT.feature_table(pd.concat([train, real, fake], ignore_index=True), FT.COMMON, "raft", use_mask=True).set_index("clip_id")
probe_vj = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(np.stack([VJ[c] for c in train.clip_id]), y_tr)
probe_ph = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(
    phys.loc[train.clip_id, FT.PHYSICS_FEATURES].to_numpy(float), y_tr)

test = pd.concat([real, fake], ignore_index=True)
test["P(fake) V-JEPA"] = probe_vj.predict_proba(np.stack([VJ[c] for c in test.clip_id]))[:, 1]
test["P(fake) physics"] = probe_ph.predict_proba(phys.loc[test.clip_id, FT.PHYSICS_FEATURES].to_numpy(float))[:, 1]
THR = {k: float(np.quantile(test[test.label == "real"][k], 0.9)) for k in ["P(fake) V-JEPA", "P(fake) physics"]}
display(test[["clip_id", "label", "pair_id", "P(fake) V-JEPA", "P(fake) physics"]].sort_values("label").round(3).head(8))
print("threshold = 90th percentile of the held-out real takes:", {k: round(v, 3) for k, v in THR.items()})

# What a pair looks like: frame 7 of a real Physics-IQ take and of the SVD-XT clip that continues the same first frame.
pairs = [(f, real[real.group == f.group].iloc[0]) for f in fake.head(3).itertuples()]
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
for j, (f, r) in enumerate(pairs):
    for i, (row, name) in enumerate([(r, "real take"), (f, "SVD-XT fake")]):
        ax[i, j].imshow(J._view_frames(row, FT.COMMON)[6]); ax[i, j].axis("off")
        ax[i, j].set_title(f"{name}, scene {f.group}\nP(fake) V-JEPA {float(test.set_index('clip_id').loc[row.clip_id, 'P(fake) V-JEPA']):.3f}", fontsize=9)
plt.suptitle("Same first frame, then real physics (top) or the generator's guess (bottom); frame 7 of 14", y=1.0)
plt.tight_layout(); plt.savefig(OUT / "twins.png", dpi=110, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 1 · PGD through V-JEPA 2
#
# The probe on pooled tokens is one linear layer: logit = w · z + b, with z the mean of the encoder's output tokens.
# The full path, frames → resize and centre crop → ViT-g encoder (fp16) → mean → w · z + b, is differentiable, so PGD runs on the clip's stored frames (512 px short side) directly.
# The attack lowers the fake logit; each frame is kept within ±ε grey levels of the original and rounded to whole levels at the end.

# %%
viz.pipeline_diagram([("14 frames", "stored clip, 512 px"), ("resize + crop", "256 x 256, as the\nV-JEPA processor"), ("ViT-g encoder", "fp16, 1,536 tokens"),
                      ("mean + probe", "w . z + b"), ("PGD", "|change| <= eps")], title="Attacking the V-JEPA probe", width=2.4)
plt.savefig(OUT / "pipeline.png", dpi=120, bbox_inches="tight"); plt.show()

vj = J.load_model("vitg", DEV)
for p in vj.parameters():
    p.requires_grad_(False)
crop = vj.config.crop_size
sc, lr = probe_vj[0], probe_vj[1]
Wv = torch.tensor(lr.coef_[0] / sc.scale_, dtype=torch.float32, device=DEV)
Bv = float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def prep(x):
    """x: (T,3,H,W) in [0,1] -> (T,3,crop,crop) normalised; the same steps as jepa_surprise.preprocess, in torch."""
    h, w = x.shape[-2:]
    s = int(round(crop * 292 / 256)) / min(h, w)
    x = F.interpolate(x, size=(int(round(h * s)), int(round(w * s))), mode="bilinear", antialias=True, align_corners=False)
    h, w = x.shape[-2:]
    top, left = (h - crop) // 2, (w - crop) // 2
    return (x[..., top:top + crop, left:left + crop] - MEAN) / STD


def vj_logit(x):
    z = vj.encoder(pixel_values_videos=prep(x[:12]).half().unsqueeze(0)).last_hidden_state.float().mean(1)[0]
    return z @ Wv + Bv


frames = {r.clip_id: J._view_frames(r, FT.COMMON)[:N_FRAMES] for r in fake.head(N_CLIPS).itertuples()}
x0s = {k: torch.from_numpy(v).permute(0, 3, 1, 2).float().div(255).to(DEV) for k, v in frames.items()}
with torch.no_grad():
    chk = {k: torch.sigmoid(vj_logit(x)).item() for k, x in x0s.items()}
print("torch path vs cached probe score (same clip):",
      {k: (round(v, 3), round(float(test.set_index("clip_id").loc[k, "P(fake) V-JEPA"]), 3)) for k, v in chk.items()})


def pgd(x0, eps, steps=STEPS):
    e, a, x = eps / 255, 2.5 * eps / 255 / steps, x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        g, = torch.autograd.grad(vj_logit(x) * 1024.0, x)            # scaled: the fp16 encoder's gradient must not underflow (sign only)
        x = (x.detach() - a * g.sign()).clamp(x0 - e, x0 + e).clamp(0, 1)
    return ((x * 255).round() / 255).detach()


advs = {(k, eps): pgd(x, eps) for k, x in x0s.items() for eps in EPS}

# %% [markdown]
# ## 2 · Scored by V-JEPA and by flow physics
#
# Every attacked clip is scored again by the V-JEPA probe, and its flow-physics features are recomputed from the attacked frames: resize to 256 px, RAFT optical flow, motion mask, the 19 statistics, the physics probe.
# The physics path was never part of the attack.

# %%
def physics_score(x):
    fr = (x.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    fr = FL.resize_short(fr, FT.COMMON.short)
    fl = FL.raft(fr)
    f = P.clip_features(fr, fl, MK.motion_mask(fl, fr), fps=FT.COMMON.fps)
    f["flow_mag_s"] = f["flow_mag"] * FT.COMMON.fps
    return float(probe_ph.predict_proba(np.array([[f[c] for c in FT.PHYSICS_FEATURES]], float))[0, 1]), f


rows, rnds = [], {}
gen = torch.Generator().manual_seed(0)
for k, x0 in x0s.items():
    pv0 = torch.sigmoid(vj_logit(x0)).item()
    pp0, f0 = physics_score(x0)
    rows.append({"clip": k, "eps": 0, "input": "clean", "P(fake) V-JEPA": pv0, "P(fake) physics": pp0})
    for eps in EPS:
        rnd = (x0 + (torch.randint(0, 2, x0.shape, generator=gen).to(DEV).float() * 2 - 1) * eps / 255).clamp(0, 1)
        rnd = (rnd * 255).round() / 255
        rnds[(k, eps)] = rnd
        for name, x in [("PGD on V-JEPA", advs[(k, eps)]), ("random ±eps", rnd)]:
            with torch.no_grad():
                pv = torch.sigmoid(vj_logit(x)).item()
            rows.append({"clip": k, "eps": eps, "input": name, "P(fake) V-JEPA": pv, "P(fake) physics": physics_score(x)[0]})
res = pd.DataFrame(rows)
res["V-JEPA flags"] = res["P(fake) V-JEPA"] > THR["P(fake) V-JEPA"]
res["physics flags"] = res["P(fake) physics"] > THR["P(fake) physics"]
summ = res.groupby(["input", "eps"], sort=False).agg(clips=("clip", "size"), vjepa_median=("P(fake) V-JEPA", "median"),
                                                     vjepa_flags=("V-JEPA flags", "mean"), physics_median=("P(fake) physics", "median"),
                                                     physics_flags=("physics flags", "mean")).reset_index()
display(summ.round(3))

# %%
k0 = next(iter(x0s)); e0 = max(EPS)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].imshow(x0s[k0][6].permute(1, 2, 0).cpu()); ax[0].set_title("SVD-XT fake, frame 7")
ax[1].imshow(advs[(k0, e0)][6].permute(1, 2, 0).cpu()); ax[1].set_title(f"after PGD on V-JEPA, eps = {e0}")
ax[2].imshow((0.5 + (advs[(k0, e0)] - x0s[k0])[6].permute(1, 2, 0).cpu().numpy() * 255 / (4 * e0)).clip(0, 1)); ax[2].set_title(f"the change x {255 // (4 * e0)}")
for a in ax:
    a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "example.png", dpi=120); plt.show()

# %% [markdown]
# What the physics detector reads is the optical flow, not the pixels. Below: RAFT flow magnitude between frames 7 and 8 of the same clip, clean, after PGD on V-JEPA and after random noise of the same size (one colour scale for all three).
# Then every clip's two scores before and after, against each detector's threshold.

# %%
def flow_of(x):
    fr = FL.resize_short((x.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8), FT.COMMON.short)
    return np.linalg.norm(FL.raft(fr)[6], axis=-1)

mags = {"clean": flow_of(x0s[k0]), f"PGD on V-JEPA, eps = {e0}": flow_of(advs[(k0, e0)]), f"random ±{e0}": flow_of(rnds[(k0, e0)])}
vmax = float(np.percentile(np.concatenate([m.ravel() for m in mags.values()]), 99))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, (name, m) in zip(ax, mags.items()):
    im = a.imshow(m, cmap="viridis", vmin=0, vmax=vmax); a.set_title(f"flow magnitude, {name}", fontsize=10); a.axis("off")
plt.colorbar(im, ax=ax, fraction=0.02, label="pixels per frame")
plt.savefig(OUT / "flow.png", dpi=110, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
order = [("clean", 0)] + [(n, e) for e in EPS for n in ["PGD on V-JEPA", "random ±eps"]]
labels = ["clean"] + [f"{'PGD' if n.startswith('PGD') else 'random'} {e}" for n, e in order[1:]]
for a, col in zip(ax, ["P(fake) V-JEPA", "P(fake) physics"]):
    for c in res["clip"].unique():
        d = res[res["clip"] == c].set_index(["input", "eps"])[col]
        a.plot(range(len(order)), [d.loc[o] for o in order], "o-", alpha=0.6, lw=1)
    a.axhline(THR[col], color="crimson", ls="--", lw=1, label="threshold (flags above)")
    a.set_xticks(range(len(order))); a.set_xticklabels(labels, rotation=20); a.set_title(col + ", one line per clip"); a.legend(fontsize=8)
    if col.endswith("V-JEPA"):
        a.set_yscale("log")
plt.tight_layout(); plt.savefig(OUT / "scores.png", dpi=110, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 3 · Control: do we recompute the physics features faithfully?
#
# The physics probe in section 2 sees features recomputed here, not the cached ones. If the recomputation differed, every physics number above would be off.
# The table compares the probe's score on the cached features with the score on features recomputed from the clean frames.

# %%
cmp = pd.DataFrame([{"clip": k, "P(fake) physics, cached": float(test.set_index("clip_id").loc[k, "P(fake) physics"]),
                     "P(fake) physics, recomputed": float(res[(res["clip"] == k) & (res["input"] == "clean")]["P(fake) physics"].iloc[0])} for k in x0s])
display(cmp.round(3))

# %% [markdown]
# ## 4 · Lessons
#
# Full run 2026-11-22: 8 SVD fakes (the held-out matched-fakes scenes), PGD 10 steps at ε = 2 and 8 grey levels. Eight clips: a demonstration, not a rate. The cell below prints the numbers.
#
# 1. **A world-model encoder is as easy to fool as a CNN.** Clean, the V-JEPA probe flags 8 of 8 fakes (median P(fake) 0.035 against a threshold of 0.002, the 90th percentile of held-out real takes). After PGD at ε = 2 it flags 0 of 8 (median 0.000). Caveat: the clean fakes score only 0.01-0.07, so "8 of 8 flagged" rests on a threshold of 0.002 fitted on 22 real takes. Being a ViT-g trained to predict masked video, not a classifier, does not protect it: the probe on top is linear and the encoder is differentiable end to end.
# 2. **Random noise of the same size does nothing** (it changes all 14 frames; PGD changes only the 12 V-JEPA reads, while physics reads all 14): 7 of 8 still flagged at ε = 2, 8 of 8 at ε = 8. The attack works because of its direction, not its size.
# 3. **The change does not transfer to the physics detector.** Flow physics (RAFT flow, motion mask, 19 hand-made statistics) flags 6 of 8 clean, 5 of 8 after the ε = 2 attack and 8 of 8 after ε = 8 (median P(fake) 0.447 -> 0.411 -> 0.518). At ε = 8 its median rises, but random ±2 noise raises it about as much (0.516), so this is noise, not the attack's direction. HYPOTHESIS: any added high-frequency noise reads as unnatural motion to the flow statistics.
# 4. **The two detectors fail differently, so running both helps against this attacker.** It does not help against an attacker who attacks both; whether the physics detector can be attacked directly, with no gradient through its numpy statistics, is notebook 08.
# 5. **Checks passed:** the differentiable torch preprocessing gives the same probe score as the cached pipeline on all 8 clips (to 0.001), and the recomputed physics score equals the cached one on all 8.

# %%
print({k: round(v, 3) for k, v in THR.items()})
print(summ.round(3).to_string(index=False))
print(cmp.round(3).to_string(index=False))
