# %% [markdown]
# # 05 · One clip arrives: is it fake?
#
# **The situation.**
# Someone sends you one video and asks "is this AI-generated?".
# You do not know which generator made it, and you have no other clips from that generator.
# All you have is a detector trained on the generators you *could* collect, and a pile of real video.
#
# **The question of this notebook.**
# Notebooks 03 and 04 scored each detector on one of our three training generators after hiding it from training (leave-one-generator-out).
# That is a lab version of the situation.
# Here we test the real version twice:
#
# 1. **Unseen, newer generators.** Train every detector on all 625 clips (3 generators), then score clips from **Sora** and **Kling**, which no detector has seen. They are 2024 models, newer than our three training generators (2023), and they are **720p-1080p**, so "low resolution = fake" points the wrong way on them.
# 2. **Blur matching.** Degrade every real clip to the resolution of the fakes, then repeat the cross-validation of 03/04. A detector that only reads sharpness should collapse; one that reads motion should not.
#
# **How a single clip is judged.** The decision threshold is set on real clips only: the score that 10% of real clips exceed.
# So "flagged" means "more fake-looking than 90% of real video". Its false-alarm rate is 10% by construction; the question is how many fakes it catches.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_BOOT = 300 if QUICK else 2000
FPR = 0.10

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from pvd import config as C, data, embed as E, features as FT, jepa_surprise as J, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "05"; OUT.mkdir(parents=True, exist_ok=True)
CFG = J.SurpriseCfg("vitg", context=8, horizon=4, stride=2)      # same surprise settings as 02/03

viz.pipeline_diagram([("one clip", "unknown generator"), ("features", "physics · surprise ·\nDINOv2 · V-JEPA tokens"),
                      ("detector", "trained on our\n3 generators + reals"), ("score vs reals", "percentile among\nreal clips"),
                      ("flag?", "above the 90th\npercentile of reals")], title="Notebook 05: judging one clip")
plt.show()

# %% [markdown]
# ## 0 · The data
#
# | set | clips | what | used for |
# |---|---|---|---|
# | training | 625 | the manifest of 00-04: 433 real (Physics-IQ lab, Vript web, Nexar dashcam, UCF-Crime CCTV), 192 fake (ModelScope, CogVideo, SVD) | fitting every detector |
# | unseen fakes | 98 | GenVidBench `6.7m` folder: 48 OpenAI Sora demo clips, 25 Kling image-to-video, 25 Kling text-to-video | the one-off test |
# | blur-matched reals | 433 | every real clip, down-scaled to 256, 480 or 704 px (the fakes' native sizes, drawn at random) and scaled back | the format test |
#
# Columns used below:
#
# | column | meaning |
# |---|---|
# | `label` | real or fake |
# | `generator` | real source, training generator, or `sora`, `kling_i2v`, `kling_t2v` |
# | `group` | scene (real) or generator (fake); CV never splits a group. Blur-matched copies keep the original's group |
# | `native_w`, `native_h` | resolution before normalisation; blur-matched copies carry the degraded size |

# %%
base = data.load_manifest(quick=False)
extra = pd.read_csv(data.EXTRA_MANIFEST)
unseen = extra[extra.source == "unseen"].reset_index(drop=True)
bm = extra[extra.source.str.endswith("+blurmatch")].reset_index(drop=True)
if QUICK:
    unseen = unseen.groupby("generator").head(4).reset_index(drop=True)
print(f"training {len(base)} | unseen fakes {len(unseen)} | blur-matched reals {len(bm)}")
display(unseen.groupby("generator").agg(n=("clip_id", "size"), native_w=("native_w", "median"),
                                        native_h=("native_h", "median"), native_fps=("native_fps", "median")))
unseen[["clip_id", "generator", "caption", "native_w", "native_h", "native_duration"]].head(6)

# %% [markdown]
# ### What the unseen fakes look like
#
# Sora's clips are OpenAI's published demos, so they are hand-picked best cases. Kling's come from users of the app.

# %%
for g in sorted(unseen.generator.unique()):
    sub = unseen[unseen.generator == g].head(3)
    clips = [FT.view_frames(r, FT.COMMON)[0] for r in sub.itertuples()]
    print(g, "|", " | ".join(sub.caption.str[:40]))
    display(viz.gif(viz.side_by_side(clips, [f"{g}: {c[:30]}" for c in sub.caption], height=180), OUT / f"unseen_{g}.gif", fps=8, width=900))

# %% [markdown]
# ## 1 · Features for every clip
#
# The same features as 03 and 04, from the same caches: flow physics (01), surprise (02), nuisance (format), DINOv2-S mean CLS, ReStraV trajectory geometry, V-JEPA 2 pooled tokens.

# %%
def table(df):
    flow = FT.feature_table(df, FT.COMMON, "raft", use_mask=True)
    sur = J.surprise_for_manifest(df, CFG, FT.COMMON).drop(columns=["cfg"])
    t = flow.merge(sur, on="clip_id")
    cls = {r.clip_id: E.dino_cls(r) for r in tqdm(df.itertuples(), total=len(df), desc="dino")}
    vj = {r.clip_id: E.vjepa_pool(r) for r in tqdm(df.itertuples(), total=len(df), desc="vjepa")}
    rs = pd.DataFrame([{"clip_id": k} | E.restrav(v) for k, v in cls.items()])
    t = t.merge(rs, on="clip_id")
    return t, cls, vj

T_base, CLS, VJ = table(base)
T_un, c2, v2 = table(unseen); CLS |= c2; VJ |= v2
T_bm, c3, v3 = table(bm); CLS |= c3; VJ |= v3
SUR = [c for c in T_base.columns if c.startswith("jepa_")]
RS = list(E.restrav(np.zeros((3, 2))))
SETS = {"nuisance only": FT.NUISANCE_FEATURES, "flow physics": FT.PHYSICS_FEATURES, "surprise": SUR,
        "physics + surprise": FT.PHYSICS_FEATURES + SUR, "ReStraV geometry": RS,
        "DINOv2-S mean CLS": "dino", "V-JEPA 2 pooled tokens": "vjepa"}

def X(t, key):
    s = SETS[key]
    if s == "dino":
        return np.stack([CLS[c].mean(0) for c in t.clip_id])
    if s == "vjepa":
        return np.stack([VJ[c] for c in t.clip_id])
    return t[s].to_numpy(float)

def probe():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))

# %% [markdown]
# ## 2 · Does the format shortcut point the right way?
#
# In training, fakes are small (256-704 px) and most reals are large. Sora and Kling are large.
# A detector that learned "small = fake" should call them real.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
for lab, d, c in [("real (training)", T_base[T_base.label == "real"], viz.REAL_C),
                  ("fake (training)", T_base[T_base.label == "fake"], viz.FAKE_C), ("unseen fake", T_un, "#6b46c1")]:
    ax[0].hist(d.native_short, bins=np.arange(0, 2300, 64), alpha=0.6, label=lab, color=c, density=True)
    ax[1].hist(d.sharpness, bins=30, alpha=0.6, label=lab, color=c, density=True)
ax[0].set(xlabel="native short side (px)", title="resolution"); ax[1].set(xlabel="log10 Laplacian variance", title="sharpness")
ax[0].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3 · Train on everything, score the unseen generators
#
# **Simple example first.** Suppose a detector gives fake probability 0.62 to the clip we were sent.
# Is that high? Only relative to what it gives *real* clips. If 90% of real clips score below 0.55, then 0.62 is flagged.
#
# **Real-clip reference scores** come from 5-fold cross-validation over real scenes: each real clip is scored by a model that never saw its scene (all training fakes are in every fold).
# **Unseen fakes** are scored by the model fitted on all 625 clips.
# From these two score sets: AUC (ranking) and the detection rate at a 10% false-alarm rate (the 90th percentile of the real scores is the threshold).

# %%
y = (T_base.label == "fake").to_numpy().astype(int); groups = T_base.group.to_numpy()
real_idx = np.flatnonzero(y == 0); fake_idx = np.flatnonzero(y == 1)

def real_reference(Xb):
    s = np.full(len(Xb), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(real_idx, groups=groups[real_idx]):
        fit = np.r_[real_idx[tr], fake_idx]
        s[real_idx[te]] = probe().fit(Xb[fit], y[fit]).predict_proba(Xb[real_idx[te]])[:, 1]
    return s[real_idx]

MODELS, REF, rows = {}, {}, []
for key in SETS:
    Xb = X(T_base, key)
    REF[key] = real_reference(Xb)
    MODELS[key] = probe().fit(Xb, y)
    thr = np.quantile(REF[key], 1 - FPR)
    su = MODELS[key].predict_proba(X(T_un, key))[:, 1]
    T_un[f"p_{key}"] = su
    for g in sorted(T_un.generator.unique()):
        m = (T_un.generator == g).to_numpy()
        yy = np.r_[np.zeros(len(REF[key])), np.ones(m.sum())].astype(int)
        ss = np.r_[REF[key], su[m]]
        gg = np.r_[groups[real_idx], T_un.group.to_numpy()[m]]
        a, lo, hi = ST.bootstrap_ci(ST.auc, yy, ss, gg, N_BOOT)
        rows.append({"detector": key, "generator": g, "n": int(m.sum()), "auc": a, "lo": lo, "hi": hi,
                     f"caught @ {int(FPR * 100)}% false alarms": float((su[m] > thr).mean())})
res_un = pd.DataFrame(rows)
caught = f"caught @ {int(FPR * 100)}% false alarms"
display(res_un.pivot(index="detector", columns="generator", values="auc").round(3))
display(res_un.pivot(index="detector", columns="generator", values=caught).round(2))
res_un.to_csv(OUT / "unseen_auc.csv", index=False)

# %%
fig, ax = plt.subplots(figsize=(10, 0.45 * len(SETS) + 1.2))
gens = sorted(T_un.generator.unique())
for j, g in enumerate(gens):
    d = res_un[res_un.generator == g].set_index("detector").loc[list(SETS)]
    yy = np.arange(len(d)) + (j - 1) * 0.22
    ax.errorbar(d.auc, yy, xerr=[d.auc - d.lo, d.hi - d.auc], fmt="o", capsize=2, label=g)
ax.set_yticks(np.arange(len(SETS)), list(SETS)); ax.axvline(0.5, color="r", ls=":")
ax.set(xlabel="AUC: held-out real clips vs unseen generator (95% CI)", title="Trained on ModelScope, CogVideo, SVD; tested on generators never seen")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4 · Blur matching: take the format away
#
# Every real clip gets a degraded copy: down-scaled to 256, 480 or 704 px (drawn at random, the three training generators' native sizes) and scaled back, exactly the path a generator's output takes through our pipeline.
# First check that it worked: the degraded reals should look like the fakes in resolution and sharpness.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
for lab, d, c in [("real, original", T_base[T_base.label == "real"], viz.REAL_C), ("real, blur-matched", T_bm, "#38a169"),
                  ("fake (training)", T_base[T_base.label == "fake"], viz.FAKE_C)]:
    ax[0].hist(d.native_short, bins=np.arange(0, 2300, 64), alpha=0.6, label=lab, color=c, density=True)
    ax[1].hist(d.sharpness, bins=30, alpha=0.6, label=lab, color=c, density=True)
ax[0].set(xlabel="native short side (px)"); ax[1].set(xlabel="sharpness (log10 Laplacian variance)")
ax[0].legend(fontsize=8); plt.tight_layout(); plt.show()
ex = T_bm.iloc[0]
o = T_base.set_index("clip_id").loc[ex.clip_id[3:]]
display(viz.gif(viz.side_by_side([FT.view_frames(o, FT.COMMON)[0], FT.view_frames(ex, FT.COMMON)[0]],
                                 ["original", f"blur-matched to {int(ex.native_short)} px"], height=220),
                OUT / "blurmatch_example.gif", fps=8, width=700))

# %% [markdown]
# **Test A: does the trained detector now call real clips fake?**
# Score each blur-matched real with the model trained on the original data, against the original 10% threshold.
# A format-reading detector flags many; a motion-reading one stays near 10%.
#
# **Test B: retrain on blur-matched data.** Replace every real clip with its degraded copy and repeat leave-one-generator-out CV (same folds as 03/04).
# If a detector's AUC holds, it did not need the format.

# %%
T_mix = pd.concat([T_bm, T_base[T_base.label == "fake"]], ignore_index=True)
ym = (T_mix.label == "fake").to_numpy().astype(int); gm = T_mix.group.to_numpy()
folds_o = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=C.SEED).split(T_base, y, groups))
folds_m = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=C.SEED).split(T_mix, ym, gm))
def oof(Xa, yy, folds):
    p = np.full(len(Xa), np.nan)
    for tr, te in folds:
        p[te] = probe().fit(Xa[tr], yy[tr]).predict_proba(Xa[te])[:, 1]
    return p
rows = []
for key in SETS:
    thr = np.quantile(REF[key], 1 - FPR)
    flagged = float((MODELS[key].predict_proba(X(T_bm, key))[:, 1] > thr).mean())
    a0, lo0, hi0 = ST.bootstrap_ci(ST.auc, y, oof(X(T_base, key), y, folds_o), ST.ci_groups(T_base), N_BOOT)
    a1, lo1, hi1 = ST.bootstrap_ci(ST.auc, ym, oof(X(T_mix, key), ym, folds_m), ST.ci_groups(T_mix), N_BOOT)
    rows.append({"detector": key, "A: blurred reals flagged": flagged, "B: CV AUC original": a0, "orig lo": lo0, "orig hi": hi0,
                 "B: CV AUC blur-matched": a1, "bm lo": lo1, "bm hi": hi1})
res_bm = pd.DataFrame(rows)
display(res_bm.round(3))
res_bm.to_csv(OUT / "blurmatch.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(13, 0.45 * len(SETS) + 1.4))
yy = np.arange(len(res_bm))
ax[0].barh(yy, res_bm["A: blurred reals flagged"], color="#38a169"); ax[0].axvline(FPR, color="k", ls=":", label="10% = no format effect")
ax[0].set_yticks(yy, res_bm.detector); ax[0].set(xlabel="fraction of blur-matched REAL clips flagged as fake", title="Test A"); ax[0].legend(fontsize=8)
for col, lo, hi, lab, off in [("B: CV AUC original", "orig lo", "orig hi", "original reals", -0.15), ("B: CV AUC blur-matched", "bm lo", "bm hi", "blur-matched reals", 0.15)]:
    ax[1].errorbar(res_bm[col], yy + off, xerr=[res_bm[col] - res_bm[lo], res_bm[hi] - res_bm[col]], fmt="o", capsize=2, label=lab)
ax[1].set_yticks(yy, []); ax[1].axvline(0.5, color="r", ls=":"); ax[1].set(xlabel="leave-one-generator-out AUC", title="Test B"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5 · The one-off report
#
# This is what you would hand back for a single clip: each detector's fake probability, where that sits among real clips, and whether it crosses the 10% false-alarm line.
# Two clips: one unseen Sora clip, and one real clip scored by a model that never saw its scene.

# %%
def report(row_t, ref_scores=None):
    out = []
    for key in SETS:
        p = float(MODELS[key].predict_proba(X(row_t, key))[:, 1][0]) if ref_scores is None else float(ref_scores[key])
        pct = 100 * (REF[key] < p).mean()
        out.append({"detector": key, "P(fake)": round(p, 3), "percentile among real clips": round(pct, 1),
                    "flagged": pct > 100 * (1 - FPR)})
    return pd.DataFrame(out)

pick = T_un[T_un.generator == "sora"].head(1) if (T_un.generator == "sora").any() else T_un.head(1)
r = unseen.set_index("clip_id").loc[pick.clip_id.iloc[0]]
display(viz.gif(FT.view_frames(r, FT.COMMON)[0], OUT / "oneoff_unseen.gif", fps=8))
print(f"clip: {r.generator} '{r.caption}' (truth: fake, generator never seen)")
rep_f = report(pick); display(rep_f)

ri = int(np.random.default_rng(1).choice(len(real_idx)))
rr = T_base.iloc[real_idx[ri]]
display(viz.gif(FT.view_frames(base.set_index("clip_id").loc[rr.clip_id], FT.COMMON)[0], OUT / "oneoff_real.gif", fps=8))
print(f"clip: real, {rr.source} '{str(rr.caption)[:60]}' (scored by a model that never saw this scene)")
rep_r = report(None, {k: REF[k][ri] for k in SETS}); display(rep_r)

# %% [markdown]
# ## 6 · What the numbers say
#
# Computed from the tables above, not written in advance.

# %%
best = res_un.groupby("detector").auc.mean().sort_values(ascending=False)
print("Mean AUC over the unseen generators:"); print(best.round(3).to_string())
print()
b = res_bm.set_index("detector")
for k in SETS:
    print(f"{k:24s} blurred reals flagged {b.loc[k, 'A: blurred reals flagged']:.2f} (10% = no effect) | "
          f"CV AUC {b.loc[k, 'B: CV AUC original']:.3f} -> {b.loc[k, 'B: CV AUC blur-matched']:.3f} after blur matching")

# %% [markdown]
# ## Caveats
#
# * Sora's clips are OpenAI's hand-picked demos; Kling's are a random sample of 50 from 210 user clips. Neither is a random sample of what the generator produces.
# * Unseen fakes have no captions, so no per-topic split.
# * Each unseen clip is its own bootstrap group; the real reference keeps its scene groups.
# * The real reference comes from 5-fold models; unseen fakes are scored by the model fitted on all data, which saw slightly more real clips.
# * The 10% threshold is estimated from 433 real clips from 4 sources. A real clip from a fifth kind of camera may sit outside that range.
# * Blur matching copies the resolution path, not each generator's compression or colour quirks.
