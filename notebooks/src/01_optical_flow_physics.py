# %% [markdown]
# # 01 · Optical-flow physics statistics
#
# **The question.**
# Does the *motion* in a generated clip obey the physics of real motion?
# That covers a car that crashes, a ball that falls, a dog that runs, or smoke that rises.
#
# **The idea in one picture.**
# Optical flow turns a video into a velocity field, one 2D vector per pixel per frame.
# Physics predicts how such fields behave.
# Falling things accelerate at a constant rate, and collisions change velocity abruptly but once.
# Image content is *carried* by the motion, so textures should not re-draw themselves.
# Motion is smooth in time.
# Turbulent fluids spread energy over scales in a known way, and hot gas rises.
# We measure each property on real and generated clips and ask how far apart they are, with honest error bars.
#
# **How to read this notebook.**
# Part A shows every measurement on toy fields where we *know* the answer.
# Part B runs them on two toy simulators, a falling ball and rising smoke, each with "fakes" that break one physical law.
# Part C moves to real data: flow method check, mask check, real vs generated per topic, and the noise floor.
#
# | feature | what it measures | physical expectation | how a fake can fail |
# |---|---|---|---|
# | `spec_slope` | log-log slope of the kinetic-energy spectrum E(k) | ≈ −5/3 in a turbulent inertial range (3D Kolmogorov); steeper for laminar flow | too smooth (too steep) or noisy (too flat) |
# | `spec_hi_frac` | energy fraction at small scales | small, decays with k | texture boiling adds small-scale "energy" |
# | `vort_kurt`, `div_kurt`, `*_tail3` | heavy tails of vorticity / divergence | intermittent: strong rare eddies, kurtosis ≫ 0 | Gaussian-like motion fields |
# | `div_vort_ratio` | compressive vs rotational motion | projected 3D flow has both; pure 2D incompressible has div = 0 | arbitrary |
# | `adv_l1`, `adv_dssim`, `adv_ratio` | photometric error after warping frame t+1 back along the flow | content is transported, so error is small | "texture swimming": pattern changes in place |
# | `accel_rel`, `hf_frac`, `flicker_peak` | temporal smoothness of the flow | smooth, no periodicity | chunk seams, periodic flicker |
# | `up_cos`, `up_frac` | mean direction vs gravity in the moving region | hot gas rises (gas topic only) | buoyancy wrong or random |
# | `vacc_med` | median vertical acceleration of the moving region | gravity for falling objects | "floaty" motion: too little acceleration |
# | `jump_rel` | largest velocity change relative to typical speed | one jump per real collision | teleports (too much), collisions without impulse (too little) |
# | `acc_cv` | irregularity of the acceleration | smooth except at contacts | jittery or rubbery motion |
# | `flow_mag_s` | mean speed (px/s) | scene-dependent | (mostly a content variable) |
#
# Most features are **general**: advection residual, temporal smoothness and trajectory statistics apply to any scene.
# The spectrum, intermittency and buoyancy features are **fluid-specific** and are read per topic.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
FLOW_METHOD = "raft"          # "raft" (torchvision raft_large) or "farneback"
N_BOOT = 300 if QUICK else 2000

import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Video, display

from pvd import config as C, data, features as FT, flow as FL, masks as MK, physics as P
from pvd import stats as ST, synthetic as S, viz
C.seed_everything()
OUT = C.OUTPUTS / "01"; OUT.mkdir(parents=True, exist_ok=True)
print("QUICK =", QUICK, "| device:", C.get_device(), "| flow:", FLOW_METHOD)

# %%
viz.pipeline_diagram([("video", "T frames"), ("optical flow", "RAFT / Farnebäck\n(T-1) × H × W × 2"),
                      ("mask", "moving region\n(same rule for all)"),
                      ("physics stats", "spectrum, vorticity,\nresidual, timing, buoyancy"),
                      ("compare", "Cohen's d, AUC,\ncluster bootstrap")],
                     title="Notebook 01 pipeline")
plt.show()

# %% [markdown]
# ### Architecture: from pixels to physics numbers
#
# RAFT is a pretrained optical-flow network; we use it as a measuring instrument, not as a detector.
# Its flow field is then reduced to 19 numbers in four groups. Three groups apply to any scene; one is fluid-specific.

# %%
from IPython.display import Image
display(Image(filename=str(C.ROOT / "docs/diagrams/raft.png")))
display(Image(filename=str(C.ROOT / "docs/diagrams/flow_features.png")))

# %% [markdown]
# ## Part A · Measurements on fields with known answers
#
# ### A1 · Vorticity and divergence
#
# Vorticity ω = ∂v/∂x − ∂u/∂y measures local spin; divergence ∇·u = ∂u/∂x + ∂v/∂y measures local expansion.
# Three textbook fields make their meaning concrete.
# Note the shear flow: it has vorticity although nothing visibly "swirls".

# %%
fields = {"solid-body rotation\nω = 2Ω = 0.10, div = 0": S.solid_body(48, 48, 0.05),
          "source\nω = 0, div = 2s = 0.10": S.source(48, 48, 0.05),
          "shear u = a·y\nω = −a = −0.05, div = 0": S.shear(48, 48, 0.05)}
fig, ax = plt.subplots(3, 3, figsize=(11, 10))
for i, (name, f) in enumerate(fields.items()):
    viz.show_field(f, name, ax[i, 0], step=4)
    viz.show_scalar(P.vorticity(f), f"vorticity (measured mean {P.vorticity(f)[3:-3,3:-3].mean():+.3f})", ax[i, 1])
    viz.show_scalar(P.divergence(f), f"divergence (measured mean {P.divergence(f)[3:-3,3:-3].mean():+.3f})", ax[i, 2])
plt.tight_layout(); plt.show()

# %% [markdown]
# ### A2 · The energy spectrum and the −5/3 law
#
# E(k) says how much kinetic energy sits at spatial scale 1/k.
# Kolmogorov's theory predicts E(k) ∝ k^(−5/3) in the inertial range of 3D turbulence.
# We build random fields with a *chosen* slope and check that the code recovers it.
# The shaded band is the fitting range: k from 4 up to a quarter of the maximum, where video compression has not yet flattened the spectrum.

# %%
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for j, slope in enumerate([-1.0, -5 / 3, -3.0]):
    f = S.powerlaw_field(256, slope=slope, seed=j)
    k, E = P.energy_spectrum(f, window=False)
    s, b = P.fit_slope(k, E, 4, 64)
    ax[j + 1].imshow(viz.flow_to_rgb(f)); ax[j + 1].axis("off")
    ax[j + 1].set_title(f"field with slope {slope:.2f}", fontsize=9)
    ax[0].loglog(k, E, label=f"built {slope:.2f} → fitted {s:.2f}")
ax[0].axvspan(4, 64, color="#edf2f7"); ax[0].set_xlabel("k (cycles per image)"); ax[0].set_ylabel("E(k)")
ax[0].legend(fontsize=8); ax[0].set_title("radially averaged spectrum")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### A3 · Advection residual: is the picture carried by the motion?
#
# If image content really moves with the flow, warping frame t+1 back along the flow reproduces frame t.
# The left pair below is a texture shifted by (2, 1) px, so the residual is almost zero.
# The right pair is the same texture replaced by new noise, so no flow can explain it.

# %%
import cv2
rng = np.random.default_rng(0)
base = cv2.GaussianBlur(rng.random((96, 96)).astype(np.float32), (0, 0), 2)
base = (255 * (base - base.min()) / np.ptp(base)).astype(np.uint8)
moved = np.roll(np.roll(base, 1, 0), 2, 1)
fresh = cv2.GaussianBlur(rng.random((96, 96)).astype(np.float32), (0, 0), 2)
fresh = (255 * (fresh - fresh.min()) / np.ptp(fresh)).astype(np.uint8)
fl = np.zeros((96, 96, 2), np.float32); fl[..., 0], fl[..., 1] = 2, 1
fig, ax = plt.subplots(1, 6, figsize=(15, 2.8))
for i, (nxt, lab) in enumerate([(moved, "translated"), (fresh, "re-synthesised")]):
    w = P.warp_back(nxt.astype(np.float32), fl)
    ax[3 * i].imshow(base, cmap="gray"); ax[3 * i].set_title("frame t")
    ax[3 * i + 1].imshow(nxt, cmap="gray"); ax[3 * i + 1].set_title(f"frame t+1 ({lab})")
    ax[3 * i + 2].imshow(np.abs(w - base)[4:-4, 4:-4], cmap="magma", vmin=0, vmax=120)
    ax[3 * i + 2].set_title(f"|warp − t|, mean {np.abs(w - base)[4:-4, 4:-4].mean():.1f}")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### A4 · Temporal flicker
#
# A periodic brightness pulse or a seam every N frames shows up as a sharp peak in the temporal spectrum of the per-frame flow magnitude.

# %%
T, fps = 80, 16
t = np.arange(T)
smooth = np.ones((T, 4, 4, 2)) * (1 + 0.1 * np.sin(2 * np.pi * 0.3 * t / fps))[:, None, None, None]
flick = np.ones((T, 4, 4, 2)) * (1 + 0.4 * (t % 16 == 0) + 0.2 * np.sin(2 * np.pi * 3 * t / fps))[:, None, None, None]
fig, ax = plt.subplots(1, 2, figsize=(11, 2.8))
for f, lab, c in [(smooth, "smooth", viz.REAL_C), (flick, "3 Hz flicker + seam every 16 frames", viz.FAKE_C)]:
    r = P.temporal_stats(f.astype(np.float32), fps=fps)
    ax[0].plot(np.linalg.norm(f, axis=-1).mean((1, 2)), color=c, label=lab)
    mag = np.linalg.norm(f, axis=-1).mean((1, 2)); x = mag - mag.mean()
    ax[1].semilogy(np.fft.rfftfreq(T, 1 / fps)[1:], (np.abs(np.fft.rfft(x * np.hanning(T))) ** 2)[1:] + 1e-12, color=c,
                   label=f"peak/median = {r['flicker_peak']:.0f} at {r['flicker_freq']:.1f} Hz")
ax[0].set(xlabel="frame", ylabel="mean |flow|"); ax[1].set(xlabel="Hz", ylabel="power")
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# ## Part B1 · A toy falling ball and four kinds of fake
#
# A ball is thrown sideways and bounces on a floor in front of a textured wall.
# Because we draw it ourselves, we know its true flow, and gravity is exactly 0.35 px/frame².
# Each fake breaks one property that generated crash and fall scenes often break:
#
# * `floaty`: gravity 4× too weak, giving the slow, dreamy motion typical of generated video;
# * `morph`: the radius and colour drift, so the object does not keep its identity;
# * `teleport`: the ball jumps 25 px sideways halfway through;
# * `passthrough`: no collision, so the ball sinks through the floor.

# %%
balls = {v: S.toy_ball(48 if QUICK else 64, 160, v, seed=1) for v in S.BALL_VARIANTS}
fig, ax = plt.subplots(len(balls), 1, figsize=(13, 2.2 * len(balls)))
for a, (v, (fr, _)) in zip(ax, balls.items()):
    viz.frame_strip(fr, 7, a, v)
plt.tight_layout(); plt.show()
viz.write_video(np.concatenate([balls[v][0] for v in S.BALL_VARIANTS], axis=2), OUT / "toy_balls.mp4", fps=16)
display(viz.gif(np.concatenate([balls[v][0] for v in S.BALL_VARIANTS], axis=2), OUT / "toy_balls.gif", fps=12, width=800))
print("left to right:", S.BALL_VARIANTS)

# %% [markdown]
# ### The trajectory view
#
# Treat the moving region as one body and follow its mean velocity over time.
# The vertical velocity of a real falling ball is a straight line (constant gravity) with sharp reversals at each bounce.
# The fakes break that picture in different ways.

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
traj = {}
for v, (fr, _) in balls.items():
    f = FL.raft(fr)
    m = MK.motion_mask(f, fr)
    vel = np.array([f[t][m[t]].mean(0) for t in range(len(f))])
    ax[0].plot(vel[:, 1], label=v, lw=1.8 if v == "real" else 1.2)
    traj[v] = P.trajectory_stats(f, m) | {"adv_l1": P.advection_residual(fr, f, m)["adv_l1"]}
ax[0].set(xlabel="frame", ylabel="vertical velocity (px/frame, + = down)", title="mean velocity of the moving region (RAFT flow)")
ax[0].legend(fontsize=8)
tt = pd.DataFrame(traj).T
tt[["vacc_med", "jump_rel", "acc_cv", "adv_l1"]].abs().plot.bar(ax=ax[1], rot=0, logy=True)
ax[1].set_title("trajectory features per toy variant (|value|, log scale)"); plt.tight_layout(); plt.show()
display(tt.round(3))

# %% [markdown]
# ## Part B2 · A toy smoke simulator and four kinds of fake
#
# The simulator advects a density field with a rising, turbulent, divergence-free velocity.
# Because we generate the velocity ourselves, we also know the **true flow**.
# Each fake breaks exactly one property:
#
# * `swim`: texture re-synthesises in place (the classic generated-video artefact);
# * `flicker`: 3 Hz brightness pulse and a texture jump every 16 frames (chunk seams);
# * `smooth`: small eddies removed (too laminar);
# * `sink`: buoyancy reversed, so the smoke falls.

# %%
toys = {v: S.toy_smoke(48 if QUICK else 80, 160, v, seed=1) for v in S.TOY_VARIANTS}
fig, ax = plt.subplots(len(toys), 1, figsize=(13, 2.2 * len(toys)))
for a, (v, (fr, _)) in zip(ax, toys.items()):
    viz.frame_strip(fr, 6, a, v)
plt.tight_layout(); plt.show()
viz.write_video(np.concatenate([toys[v][0] for v in S.TOY_VARIANTS], axis=2), OUT / "toy_variants.mp4", fps=16)
display(viz.gif(np.concatenate([toys[v][0] for v in S.TOY_VARIANTS], axis=2), OUT / "toy_smoke.gif", fps=12, width=800))
print("left to right:", S.TOY_VARIANTS)

# %% [markdown]
# ### B2a · Does the flow estimator recover the true motion?
#
# End-point error (EPE) is the mean length of the difference vector between estimated and true flow, in pixels.
# Smoke violates the brightness-constancy assumption behind every optical-flow method, so we expect errors well above the ~1 px RAFT reaches on rigid scenes.

# %%
fr, true = toys["real"]
t0 = time.time(); raft_f = FL.raft(fr[:17]); t_raft = time.time() - t0
t0 = time.time(); farn_f = FL.farneback(fr[:17]); t_farn = time.time() - t0
plume = fr[:16].mean(-1) > 40
epe = lambda f: np.linalg.norm(f - true[:16], axis=-1)[plume].mean()
print(f"true speed in plume: {np.linalg.norm(true[:16], axis=-1)[plume].mean():.2f} px/frame")
print(f"RAFT      EPE {epe(raft_f):.2f} px   ({t_raft / 16 * 1000:.0f} ms/pair)")
print(f"Farnebäck EPE {epe(farn_f):.2f} px   ({t_farn / 16 * 1000:.0f} ms/pair)")
fig, ax = plt.subplots(1, 5, figsize=(15, 3.2))
ax[0].imshow(fr[8]); ax[0].set_title("frame"); ax[0].axis("off")
for a, (f, lab) in zip(ax[1:4], [(true[8], "true flow"), (raft_f[8], "RAFT"), (farn_f[8], "Farnebäck")]):
    a.imshow(viz.flow_to_rgb(f, max_mag=4)); a.set_title(lab); a.axis("off")
viz.color_wheel(ax[4]); plt.tight_layout(); plt.show()

# %% [markdown]
# ### B2b · Each smoke fake against the real toy, feature by feature
#
# Features are computed on the RAFT flow (what we would have on real data), in the plume mask.
# Read across a row: a good feature moves for the fake that breaks *its* property and stays put for the others.

# %%
rows = {}
for v, (fr, _) in toys.items():
    f = FL.raft(fr)
    m = MK.motion_mask(f, fr)
    rows[v] = P.clip_features(fr, f, m, fps=16)
toy_tab = pd.DataFrame(rows).T
cols = ["spec_slope", "spec_hi_frac", "vort_kurt", "adv_l1", "adv_dssim", "accel_rel", "hf_frac", "flicker_peak", "up_cos"]
rel = (toy_tab[cols] - toy_tab.loc["real", cols]) / (toy_tab[cols].abs().max() + 1e-9)
fig, ax = plt.subplots(figsize=(11, 3))
im = ax.imshow(rel.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right"); ax.set_yticks(range(len(rel)), rel.index)
for i in range(len(rel)):
    for j in range(len(cols)):
        ax.text(j, i, f"{toy_tab[cols].values[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, ax=ax, label="change vs real (scaled)"); ax.set_title("Toy fakes: raw values, colour = change vs real")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### B2c · Explainability: *where* does each feature come from?
#
# For flow features the explanation is the field itself; no saliency method is needed.
# Below: the vorticity map, and the per-pixel advection residual for the real toy and the `swim` fake.
# Bright residual means "this part of the picture changed without being carried by the motion".

# %%
fig, ax = plt.subplots(2, 4, figsize=(14, 6.5))
for i, v in enumerate(["real", "swim"]):
    fr, _ = toys[v]
    f = FL.raft(fr[:12])
    g = fr.astype(np.float32).mean(-1) / 255
    res = np.abs(P.warp_back(g[6], f[5]) - g[5])
    ax[i, 0].imshow(fr[5]); ax[i, 0].set_title(f"{v}: frame")
    ax[i, 1].imshow(viz.flow_to_rgb(f[5])); ax[i, 1].set_title("flow")
    viz.show_scalar(P.vorticity(f[5]), "vorticity", ax[i, 2])
    ax[i, 3].imshow(res, cmap="magma", vmin=0, vmax=0.25); ax[i, 3].set_title(f"advection residual (mean {res[g[5] > 0.16].mean():.3f})")
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Part C · Real and generated clips
#
# ### C0 · Load the manifest and fix the view
#
# Every clip is seen in the **common view**: about 8 fps, first 14 frames, 256 px short side.
# That is the lowest common denominator of the web fakes (SVD is 14 frames, ModelScope is 256 px).
# It throws information away, but it makes real and fake comparable.
# The main comparison is **real web clips (Vript) vs generated clips, topic by topic**; Physics-IQ lab clips are a second real source.

# %%
df = data.load_manifest(quick=QUICK, n_quick=12)
VIEW = FT.COMMON
print(len(df), "clips:", df.groupby(["source", "topic"]).size().to_dict(), "| view:", VIEW)

# %% [markdown]
# ### C1 · RAFT vs Farnebäck on real data
#
# Both methods on a few clips: how much do they agree, and do the *features* agree?

# %%
sub = df.sample(frac=1, random_state=0).groupby("label").head(3)
cmp_rows = []
for _, r in sub.iterrows():
    fr, fr_raft, _ = FT.clip_flow(r, VIEW, "raft")
    _, fr_farn, _ = FT.clip_flow(r, VIEW, "farneback")
    d = np.linalg.norm(fr_raft - fr_farn, axis=-1).mean()
    cmp_rows.append({"clip": f"{r.generator}/{r.topic}", "|raft|": np.linalg.norm(fr_raft, axis=-1).mean(),
                     "|farn|": np.linalg.norm(fr_farn, axis=-1).mean(), "mean |raft − farn| px": d})
display(pd.DataFrame(cmp_rows).round(2))
r = sub.iloc[0]
fr, f1, _ = FT.clip_flow(r, VIEW, "raft"); _, f2, _ = FT.clip_flow(r, VIEW, "farneback")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
ax[0].imshow(fr[5]); ax[1].imshow(viz.flow_to_rgb(f1[5])); ax[2].imshow(viz.flow_to_rgb(f2[5]))
for a, t in zip(ax, ["frame", "RAFT", "Farnebäck"]): a.set_title(t); a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### C2 · How good is the cheap motion mask?
#
# Physics-IQ ships motion masks for its real clips.
# We use them only to *score* our heuristic mask (intersection over union), never as features, because fakes have no such masks.

# %%
ious = []
for _, r in df[df.source == "physics_iq"].head(4 if QUICK else 30).iterrows():
    mpath = C.RAW / "physics_iq" / "video-masks" / "real" / "16FPS" / os.path.basename(r.src_path).replace("testing-videos", "video-masks")
    if not mpath.exists():
        continue
    gt = data.load_video(mpath, gray=True)
    fr, f, fps = FT.clip_flow(r, VIEW, "raft")
    gt = data.common_view(gt, r.fps, VIEW.fps)[: len(f)]
    gt = FL.resize_short(gt, VIEW.short) > 127
    ours = MK.motion_mask(f, fr)
    n = min(len(gt), len(ours))
    ious.append({"scenario": r.scenario, "IoU": MK.iou(ours[:n], gt[:n]), "gt_frac": gt.mean(), "ours_frac": ours.mean()})
iou_df = pd.DataFrame(ious)
display(iou_df.round(3))
if len(iou_df):
    print(f"median IoU {iou_df.IoU.median():.2f} over {len(iou_df)} real clips")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    ax[0].imshow(fr[5]); ax[1].imshow(gt[5], cmap="gray"); ax[2].imshow(ours[5], cmap="gray")
    for a, t in zip(ax, ["frame", "Physics-IQ mask", "our motion mask"]): a.set_title(t); a.axis("off")
    plt.tight_layout(); plt.show()

# %% [markdown]
# ### C3 · Compute all features (cached)
#
# Flow fields are cached in `data/cache/flow/<method>/<view>/` and features in `data/cache/features/`, so re-runs are fast.

# %%
t0 = time.time()
feat = FT.feature_table(df, VIEW, FLOW_METHOD, use_mask=True)
print(f"{len(feat)} clips in {time.time() - t0:.0f} s")
FEATS = FT.PHYSICS_FEATURES
feat[["generator", "topic"] + FEATS[:6]].head()

# %% [markdown]
# ### C4 · Energy spectra, real vs generated, per topic
#
# The −5/3 reference only means something for turbulent fluids (gas, liquid). For other topics the spectrum just shows how much fine-scale motion there is.

# %%
cats = [t for t in C.TOPIC_ORDER if t in set(feat.topic) and feat[feat.topic == t].label.nunique() == 2]
ncol = min(4, len(cats)); nrow = int(np.ceil(len(cats) / ncol))
fig, ax = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.6 * nrow), squeeze=False)
for a in ax.ravel()[len(cats):]: a.axis("off")
for a, cat in zip(ax.ravel(), cats):
    medians = []
    for lab, c in [("real", viz.REAL_C), ("fake", viz.FAKE_C)]:
        specs = []
        for _, r in feat[(feat.topic == cat) & (feat.label == lab)].iterrows():
            _, f, _ = FT.clip_flow(r, VIEW, FLOW_METHOD)
            k, E = P.mean_spectrum(f)
            specs.append(E / E.sum())
            a.loglog(k, E / E.sum(), color=c, alpha=0.15, lw=0.8)
        if specs:
            medians.append(np.median(specs, 0))
            a.loglog(k, medians[-1], color=c, lw=2.5, label=f"{lab} median (n={len(specs)})")
    if medians:
        a.loglog(k[3:], 0.5 * (k[3:] / k[3]) ** (-5 / 3) * medians[0][3], "k--", lw=1, label="−5/3")
    a.axvspan(4, k.max() / 4, color="#edf2f7", zorder=0)
    a.set(title=cat, xlabel="k (cycles per short side)", ylabel="E(k) / ΣE"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "spectra.png", dpi=120); plt.show()

# %% [markdown]
# ### C5 · Side by side: one real and one generated clip per topic

# %%
for cat in cats:
    pair = [feat[(feat.topic == cat) & (feat.label == lab)] for lab in ("real", "fake")]
    if any(len(p) == 0 for p in pair):
        continue
    fig, ax = plt.subplots(2, 4, figsize=(14, 5.5))
    for i, p in enumerate(pair):
        r = p.iloc[0]
        fr, f, _ = FT.clip_flow(r, VIEW, FLOW_METHOD)
        t = len(f) // 2
        m = MK.motion_mask(f, fr)
        ax[i, 0].imshow(fr[t]); ax[i, 0].set_title(f"{r.label} · {r.generator}\n{str(r.caption)[:40]}", fontsize=8)
        ax[i, 1].imshow(viz.flow_to_rgb(f[t])); ax[i, 1].set_title("flow")
        viz.show_scalar(P.vorticity(f[t]) * m[t], "vorticity (masked)", ax[i, 2])
        g = fr.astype(np.float32).mean(-1) / 255
        ax[i, 3].imshow(np.abs(P.warp_back(g[t + 1], f[t]) - g[t]), cmap="magma", vmin=0, vmax=0.2)
        ax[i, 3].set_title("advection residual")
        for a in ax[i]: a.axis("off")
    plt.suptitle(cat); plt.tight_layout(); plt.show()

# %%
# Flow colour-wheel videos (real | fake), written to outputs/01/
for cat in cats:
    vids = []
    for lab in ("real", "fake"):
        d = feat[(feat.topic == cat) & (feat.label == lab)]
        if len(d):
            fr, f, fps = FT.clip_flow(d.iloc[0], VIEW, FLOW_METHOD)
            fr = fr[:, :256, :256]; fc = np.stack([viz.flow_to_rgb(x) for x in f])[:, :256, :256]
            vids.append(np.concatenate([fr[:-1], fc], axis=1))
    if len(vids) == 2:
        n = min(len(v) for v in vids)
        p = viz.write_video(np.concatenate([v[:n] for v in vids], axis=2), OUT / f"flow_{cat}.mp4", fps=4)
        print("wrote", p.relative_to(C.ROOT), "(left: real frame over flow, right: fake)")
for cat in cats:
    p = OUT / f"flow_{cat}.mp4"
    if p.exists():
        print(cat, "(top: frame, bottom: flow colour; left: real, right: fake)")
        display(viz.gif_from_video(p, fps=4, width=520))

# %% [markdown]
# ### C6 · Summary table: effect sizes with cluster-bootstrap CIs
#
# * **Cohen's d** = (fake mean − real mean) / pooled SD. |d| ≈ 0.2 small, 0.5 medium, 0.8 large.
# * **AUC** = probability that a random fake scores higher than a random real clip. 0.5 = no separation, and values below 0.5 mean "lower for fakes".
# * CIs resample **groups** (scenes for real clips, generators for fakes), because clips of one scene are not independent.
#   With only 3 web generators, the fake side has just 3 groups, so the CIs are wide on purpose.
# * The **nuisance** rows (sharpness, resolution, brightness) are the bar to beat. A physics feature that does no better than sharpness tells us nothing about physics on this data.

# %%
tab = ST.feature_table(feat, FEATS + FT.NUISANCE_FEATURES, n_boot=N_BOOT)
tab["kind"] = np.where(tab.feature.isin(FT.NUISANCE_FEATURES), "nuisance", "physics")
display(tab[["feature", "kind", "real_median", "fake_median", "cohens_d", "d_lo", "d_hi", "auc", "auc_lo", "auc_hi"]].round(3))
tab.to_csv(OUT / f"feature_table_{VIEW.name}.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(13, 0.35 * len(tab) + 1.5))
viz.forest(tab, ax[0]); viz.forest(tab, ax[1], "auc", "auc_lo", "auc_hi", "AUC (fake = positive)")
for a in ax:
    for lbl in a.get_yticklabels():
        if lbl.get_text() in FT.NUISANCE_FEATURES: lbl.set_color("#c53030")
ax[0].set_title("effect size (red labels = nuisance)"); plt.tight_layout(); plt.show()

# %%
# The same AUC per topic: does a feature separate crashes but not animals?
per_cat = []
for cat in cats:
    d = feat[feat.topic == cat]
    if d.label.nunique() == 2:
        t = ST.feature_table(d, FEATS + FT.NUISANCE_FEATURES, n_boot=max(100, N_BOOT // 3))
        per_cat.append(t.assign(topic=cat)[["topic", "feature", "auc", "auc_lo", "auc_hi", "cohens_d"]])
per_cat = pd.concat(per_cat)
pv = per_cat.pivot(index="feature", columns="topic", values="auc")
display(pv.round(2))
fig, ax = plt.subplots(figsize=(1.1 * pv.shape[1] + 3, 0.32 * len(pv) + 1.5))
im = ax.imshow(pv.values, cmap="RdBu_r", vmin=0, vmax=1)
ax.set_xticks(range(pv.shape[1]), pv.columns, rotation=30, ha="right"); ax.set_yticks(range(len(pv)), pv.index)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        ax.text(j, i, f"{pv.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, ax=ax, label="AUC (fake = positive)"); ax.set_title("AUC per feature and topic"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### C6b · Source control: real vs real
#
# The same AUC computed between the two **real** sources, Physics-IQ lab clips and Vript web clips.
# If a feature separates two real sources as well as it separates real from fake, it measures *source*, not fakeness.

# %%
rr = feat[feat.label == "real"].assign(label=lambda d: np.where(d.source == "vript", "fake", "real"))
if rr.label.nunique() == 2:
    src_tab = ST.feature_table(rr, FEATS + FT.NUISANCE_FEATURES, n_boot=max(100, N_BOOT // 3))
    cmp = tab.set_index("feature")[["auc"]].join(src_tab.set_index("feature")[["auc"]], rsuffix="_lab_vs_web")
    cmp.columns = ["AUC real vs fake", "AUC Physics-IQ vs Vript (both real)"]
    display(cmp.round(2))

# %%
fig, ax = plt.subplots(2, 4, figsize=(14, 6))
for a, f in zip(ax.ravel(), list(tab.feature[:8])):
    viz.real_vs_fake(feat, f, a)
plt.suptitle("Top 8 features by |AUC − 0.5|, every dot is a clip"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### C7 · The noise floor: take 1 vs take 2
#
# For each feature we compare two numbers:
# the median |take 1 − take 2| difference over the same scene and camera (real-vs-real noise), and
# the median |real − fake| difference over random real–fake pairs.
# A ratio near 1 means the feature varies as much between two real takes as between real and fake.

# %%
real = feat[feat.source == "physics_iq"]
pairs = real.pivot_table(index=["pair_id", "perspective"], columns="take_num", values=FEATS + FT.NUISANCE_FEATURES)
fake = feat[feat.label == "fake"]
snr = []
rng = np.random.default_rng(0)
for f in FEATS + FT.NUISANCE_FEATURES:
    if (f, 1.0) not in pairs or (f, 2.0) not in pairs:
        continue
    noise = (pairs[(f, 1.0)] - pairs[(f, 2.0)]).abs().median()
    a, b = real[f].dropna().to_numpy(), fake[f].dropna().to_numpy()
    if not len(a) or not len(b):
        continue
    sig = np.median(np.abs(rng.choice(a, 2000) - rng.choice(b, 2000)))
    snr.append({"feature": f, "take_noise": noise, "real_fake_gap": sig, "ratio": sig / (noise + 1e-12)})
snr = pd.DataFrame(snr).sort_values("ratio", ascending=False)
display(snr.round(3))
print("pairs available:", pairs.dropna().shape[0])

# %% [markdown]
# ## Caveats (read before believing any number above)
#
# * **Brightness constancy is violated by smoke.** Smoke is semi-transparent and changes density, so optical flow is an *apparent* motion, not the gas velocity. Part B1 measures how far off RAFT is even on a toy.
# * **Compression flattens and cuts the high-k spectrum.** Every clip went through H.264 at CRF 23, and many fakes were compressed before that. The slope is fitted only up to k_max/4 for this reason.
# * **The −5/3 law is for 3D isotropic turbulence.** A camera sees a 2D projection, integrated through a semi-transparent volume, of a flow that is rarely in an inertial range at lab scale. Real clips need not show −5/3; what matters is whether real and fake *differ*.
# * **Format confounds.** Real clips are 4K lab footage and fakes are low-resolution web generations. Compare every physics AUC with the nuisance rows.
# * **Content confounds.** Physics-IQ is a tabletop lab; Vript and the fakes are web scenes, matched by topic only, not by exact content. A difference can be about *what* is filmed. The clean test is the matched set in `data/generated_matched/`.
# * **Few groups.** Three web generators means the fake side of every CI rests on three clusters.
