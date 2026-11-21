# %% [markdown]
# # 02 · V-JEPA 2 "surprise"
#
# **The question.**
# A video model trained on a million hours of real video has learned what usually happens next:
# that a dropped object falls, that a car stops at a wall, that smoke rises.
# Is a generated clip, with its floaty motion, teleports and morphing objects, *harder to predict* for it than a real one?
#
# **The method** (Garrido et al. 2025, adapted to V-JEPA 2):
# show the model M frames of context, ask its predictor for the latent representation of the next N frames,
# and compare with the representation the encoder gives the real next N frames.
# The distance is the **surprise**. Sliding the window gives a surprise curve over time.
#
# **What makes the score usable on one clip:** controls.
# Each clip is also scored time-reversed, upside down and frame-shuffled.
# These are known physics violations of the *same content*, so they give a scale even with n = 1.
#
# **Model:** `facebook/vjepa2-vitg-fpc64-256` (ViT-g, 1 B parameters, fp16). It peaks at about 2.9 GB, so it fits a 16 GB GPU easily.
# The 384 px variant also fits, but the web fakes are natively 256 px, so 384 would only upsample them.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
MODEL = "vitg"                       # vitl | vith | vitg | vitg384
N_BOOT = 300 if QUICK else 2000

import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from IPython.display import Video, display

from pvd import config as C, data, features as FT, jepa_surprise as J, stats as ST, synthetic as S, viz
C.seed_everything()
OUT = C.OUTPUTS / "02"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()
print("QUICK =", QUICK, "| device:", DEV, "| model:", J.MODEL_IDS[MODEL])

# Two window settings: the native view has 80 frames at 16 fps, the common view has 14 frames at ~8 fps.
CFG_NATIVE = J.SurpriseCfg(MODEL, context=8, horizon=8, stride=8)     # Yuan et al.: window 16, context 8, stride 8
CFG_COMMON = J.SurpriseCfg(MODEL, context=8, horizon=4, stride=2)     # 2 windows fit in 14 frames

# %% [markdown]
# ## 1 · How the score is computed
#
# **One pitfall.** `transformers`' `VJEPA2Model.forward` encodes the *whole* clip and then hands the context tokens to the predictor.
# Those tokens have already attended to the future frames, which leaks the answer.
# We encode the context frames on their own instead (`src/pvd/jepa_surprise.py`), as in the original method.

# %%
fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), gridspec_kw={"height_ratios": [1, 1.4]})
viz.pipeline_diagram([("past M frames", "context"), ("encoder", "context-only pass"), ("predictor", "→ predicted latents\nof next N frames"),
                      ("‖ ẑ − LN(z) ‖₁", "per token → surprise"), ("encoder", "full-window pass\n→ target latents z")],
                     ax=ax[0], colors=["#ebf4ff", "#ebf4ff", "#fefcbf", "#fed7d7", "#e6fffa"])
viz.jepa_window_diagram(48, CFG_NATIVE.context, CFG_NATIVE.horizon, CFG_NATIVE.stride, 4, ax=ax[1])
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Architecture of the surprise score
#
# The real model sizes (ViT-g: 40 layers, width 1408; predictor: 12 layers, width 384) and the token counts for one window.

# %%
from IPython.display import Image
display(Image(filename=str(C.ROOT / "docs/diagrams/vjepa_surprise.png")))

# %% [markdown]
# ## 2 · Sanity check: is the predictor better than trivial guesses?
#
# If the surprise metric is meaningful, the predictor must beat
# (a) predicting zeros, (b) copying the last context frame's latents, and it should *not* gain from the leaky full-clip encoding.

# %%
df_all = pd.read_csv(C.MANIFEST)
probe_row = df_all[(df_all.scenario == "paper-smoke") & (df_all.take_num == 1) & (df_all.perspective == "center")].iloc[0]
model = J.load_model(MODEL, DEV)
dt = next(model.parameters()).dtype
v = J.preprocess(data.load_video(C.ROOT / probe_row.path)[:16], model.config.crop_size).to(DEV, dt).unsqueeze(0)
M, N, per = 8, 8, (model.config.crop_size // model.config.patch_size) ** 2
nc, nt = (M // 2) * per, (N // 2) * per
with torch.inference_mode():
    zc = model.encoder(pixel_values_videos=v[:, :M]).last_hidden_state
    za = model.encoder(pixel_values_videos=v).last_hidden_state
    tgt = F.layer_norm(za[:, nc:nc + nt].float(), (za.shape[-1],))
    ci, ti = [torch.arange(nc, device=DEV)[None]], [torch.arange(nc, nc + nt, device=DEV)[None]]
    pred = model.predictor(encoder_hidden_states=zc, context_mask=ci, target_mask=ti).last_hidden_state.float()
    leak = model.predictor(encoder_hidden_states=za, context_mask=ci, target_mask=ti).last_hidden_state.float()
    last = F.layer_norm(zc[:, nc - per:nc].float(), (za.shape[-1],)).repeat(1, N // 2, 1)
base = pd.Series({"predictor (context-only encoding)": (pred - tgt).abs().mean().item(),
                  "predictor (leaky full encoding)": (leak - tgt).abs().mean().item(),
                  "copy last context tubelet": (last - tgt).abs().mean().item(),
                  "predict zeros": tgt.abs().mean().item()}, name="L1 to target")
display(base.round(4).to_frame())
base.plot.barh(color=[viz.REAL_C, "#a0aec0", "#a0aec0", "#a0aec0"], figsize=(7, 2.2)); plt.xlabel("L1 (lower = better prediction)"); plt.show()

# %% [markdown]
# ## 3 · Simple example: one real clip, its surprise curve and its controls

# %%
frames = data.load_video(C.ROOT / probe_row.path)
res = {k: J.surprise_for_frames(J.make_control(frames, k), CFG_NATIVE) for k in J.CONTROLS}
colors = {"original": viz.REAL_C, "reversed": "#805ad5", "vflip": "#d69e2e", "shuffled": "#e53e3e"}
fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
for k, r in res.items():
    ax[0].plot(r["t"] / 16, r["curve"], "o-", color=colors[k], label=f"{k} (max {r['max']:.3f})")
ax[0].set(xlabel="time of first predicted frame (s)", ylabel="surprise (L1)", title=f"{probe_row.scenario}, take 1")
ax[0].legend(fontsize=8)
viz.frame_strip(frames, 5, ax[1], "the clip"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### 3b · A known event: a hidden cut
#
# Intuitive-physics tests (IntPhys, Garrido et al.) show a model an impossible event, such as an object that teleports.
# We make one from a real clip: play frames 0–39, then jump straight to frame 64.
# Surprise should spike in the window that predicts across the cut, and only there.

# %%
cut = np.concatenate([frames[:40], frames[64:80]])
fine = J.SurpriseCfg(MODEL, context=8, horizon=4, stride=2)
r_orig = J.surprise_for_frames(frames[:56], fine)
r_cut = J.surprise_for_frames(cut, fine)
fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(r_orig["t"], r_orig["curve"], "o-", color=viz.REAL_C, label="original")
ax.plot(r_cut["t"], r_cut["curve"], "o-", color=viz.FAKE_C, label="with a cut at frame 40")
ax.axvline(40, color="k", ls="--", lw=1); ax.text(40.5, ax.get_ylim()[1], "cut", va="top")
ax.set(xlabel="first predicted frame", ylabel="surprise"); ax.legend(); plt.show()

# %% [markdown]
# ### 3c · Does V-JEPA see the toy fakes from notebook 01?
#
# Both toys, the falling ball and the smoke plume, are far from V-JEPA's training distribution, so this is a weak test.
# It still shows whether the score reacts *at all* to floaty gravity, morphing, teleports, missing collisions, texture swimming or flicker.
# The curve over time matters most for the teleport: the spike should sit where the jump happens.

# %%
fine = J.SurpriseCfg(MODEL, context=8, horizon=4, stride=2)
toy_rows, curves = [], {}
for kind, variants, make in [("ball", S.BALL_VARIANTS, lambda v: S.toy_ball(48, 256, v, seed=2)),
                             ("smoke", S.TOY_VARIANTS, lambda v: S.toy_smoke(48, 256, v, seed=2))]:
    for vname in variants:
        fr, _ = make(vname)
        rr = J.surprise_for_frames(fr, fine)
        curves[(kind, vname)] = rr
        toy_rows.append({"toy": kind, "variant": vname, "max": rr["max"], "mean": rr["mean"]})
toy_s = pd.DataFrame(toy_rows)
display(toy_s.round(4))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.4))
for i, kind in enumerate(["ball", "smoke"]):
    d = toy_s[toy_s.toy == kind].set_index("variant")
    ax[i].barh(d.index, d["max"], color=[viz.REAL_C] + [viz.FAKE_C] * (len(d) - 1))
    ax[i].set(title=f"toy {kind}: max surprise", xlim=(d["max"].min() * 0.97, d["max"].max() * 1.01))
for v in ["real", "teleport", "passthrough"]:
    r = curves[("ball", v)]; ax[2].plot(r["t"], r["curve"], "o-", label=v)
ax[2].axvline(24, color="k", ls="--", lw=1); ax[2].text(24.3, ax[2].get_ylim()[1], "teleport", va="top", fontsize=8)
ax[2].set(title="ball: surprise over time", xlabel="first predicted frame"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4 · Spatial surprise heatmap
#
# The per-token error, reshaped to the 16×16 patch grid of each predicted tubelet and upsampled.
# **It is the model's prediction error, not a manipulation location.**
# Real but unusual motion (a flame flaring up) is bright too.
# The overlay covers only the model's centre crop.

# %%
def heatmap_video(frames, cfg, path, fps=16):
    r = J.surprise_for_frames(frames, cfg)
    top, left, h, w = J.crop_box(*frames.shape[1:3])
    crop = frames[:, top:top + h, left:left + w]
    tub, out = 2, []
    vmax = np.percentile(r["maps"], 99)
    for i, s in enumerate(r["t"]):
        for j in range(cfg.horizon):
            t = s + j
            if t < len(crop):
                out.append(viz.overlay_heat(crop[t:t + 1], r["maps"][i, j // tub][None], vmax=vmax)[0])
    return viz.write_video(np.stack(out), path, fps=fps), r

p, r_map = heatmap_video(frames, CFG_NATIVE, OUT / f"heatmap_{probe_row.scenario}.mp4")
display(viz.gif_from_video(p, width=320))
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for a, i in zip(ax, np.linspace(0, len(r_map["t"]) - 1, 4).astype(int)):
    t = int(r_map["t"][i])
    top, left, h, w = J.crop_box(*frames.shape[1:3])
    a.imshow(viz.overlay_heat(frames[t:t + 1, top:top + h, left:left + w], r_map["maps"][i, :1], label="")[0])
    a.set_title(f"frame {t}"); a.axis("off")
plt.suptitle("model prediction error (not manipulation location)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### 4b · Heatmaps on a real and a generated clip of the same topic
#
# Same model, same settings: where does it fail to predict the future, in a real crash and in a generated one?

# %%
mf = pd.read_csv(C.MANIFEST)
for t in ["crash", "falling_rigid", "gas"]:
    pair = [mf[(mf.topic == t) & mf.source.isin(["nexar", "vript"])], mf[(mf.topic == t) & (mf.label == "fake")]]
    if any(len(x) == 0 for x in pair):
        continue
    rows_ = [x.sample(1, random_state=2).iloc[0] for x in pair]
    tiles = []
    for r in rows_:
        fr = data.load_video(C.ROOT / r.path)[:48]
        hp, _ = heatmap_video(fr, fine, OUT / f"heatmap_{t}_{r.label}.mp4", fps=r.fps)
        tiles.append(data.load_video(hp)[:24])
    print(f"{t}: real = {rows_[0].caption[:50]} | fake ({rows_[1].generator}) = {rows_[1].caption[:50]}")
    display(viz.gif(viz.side_by_side(tiles, ["REAL", f"FAKE {rows_[1].generator}"], height=240), OUT / f"heatmap_{t}_pair.gif", fps=6, width=640, max_frames=24))

# %% [markdown]
# ## 5 · Real vs generated, in the common view
#
# Common view: about 8 fps, first 14 frames, so every clip gets the same number of windows (2).
# Without that, max surprise would grow with clip length alone.

# %%
df = data.load_manifest(quick=QUICK, n_quick=12)
t0 = time.time()
sur = J.surprise_for_manifest(df, CFG_COMMON, FT.COMMON)
print(f"{len(sur)} clips × {len(J.CONTROLS)} versions in {time.time() - t0:.0f} s")
sur = df.merge(sur, on="clip_id")
sur.to_csv(OUT / f"surprise_common_{CFG_COMMON.tag()}.csv", index=False)

# %% [markdown]
# ### 5a · Where does each clip sit relative to its own controls?
#
# Each line is one clip: the dot is the original, the marks are its three manipulated versions.
# For a physical clip we expect the original to sit *below* its broken versions.

# %%
long = []
for _, r in sur.iterrows():
    rr = J.surprise_for_row(r, CFG_COMMON, FT.COMMON)
    for k in J.CONTROLS:
        long.append({"clip_id": r.clip_id, "label": r.label, "generator": r.generator, "control": k, "max": rr[k]["max"]})
long = pd.DataFrame(long)
wide = long.pivot(index="clip_id", columns="control", values="max").join(sur.set_index("clip_id")[["label", "generator"]])
wide = wide.sort_values(["label", "original"])
fig, ax = plt.subplots(figsize=(12, 3.8))
x = np.arange(len(wide))
for k, m in [("reversed", "^"), ("vflip", "v"), ("shuffled", "x")]:
    ax.scatter(x, wide[k], marker=m, color=colors[k], s=22, label=k)
ax.scatter(x, wide["original"], color=[viz.REAL_C if l == "real" else viz.FAKE_C for l in wide.label], s=34, zorder=3, label="original")
ax.vlines(x, wide[["reversed", "vflip", "shuffled", "original"]].min(axis=1), wide[["reversed", "vflip", "shuffled", "original"]].max(axis=1), color="#cbd5e0", lw=0.8)
nreal = (wide.label == "real").sum()
ax.axvline(nreal - 0.5, color="k", lw=1); ax.text(nreal / 2, ax.get_ylim()[1], "real", ha="center", va="top")
ax.text(nreal + (len(wide) - nreal) / 2, ax.get_ylim()[1], "generated", ha="center", va="top")
ax.set(xticks=[], ylabel="max surprise", title="Each clip and its controls"); ax.legend(fontsize=8, ncol=4)
plt.tight_layout(); plt.show()
print("fraction of clips whose original is below ALL its controls:",
      wide.assign(below=wide.original < wide[["reversed", "vflip", "shuffled"]].min(axis=1)).groupby("label").below.mean().round(2).to_dict())

# %% [markdown]
# ### 5b · ROC and AUC with cluster-bootstrap CIs
#
# The candidate scores: raw max and mean surprise, the distance variants (L2, cosine; Yuan et al. use cosine),
# and the control ratios (original / control). For comparison, the nuisance sharpness score from notebook 01, if cached.

# %%
from sklearn.metrics import roc_curve
SCORES = [c for c in sur.columns if c.startswith("jepa_")]
tab = ST.feature_table(sur, SCORES, n_boot=N_BOOT)
nuis = FT.feature_table(df, FT.COMMON, "raft", use_mask=True)
tab = pd.concat([tab, ST.feature_table(nuis, ["sharpness", "native_short", "eff_fps", "native_fps"], n_boot=N_BOOT)]).reset_index(drop=True)
display(tab[["feature", "real_median", "fake_median", "cohens_d", "auc", "auc_lo", "auc_hi"]].round(3))
tab.to_csv(OUT / "surprise_auc_common.csv", index=False)
y = (sur.label == "fake").astype(int)
fig, ax = plt.subplots(figsize=(4.5, 4.5))
for s in ["jepa_max", "jepa_mean", "jepa_cos_max", "jepa_ratio_shuffled"]:
    fpr, tpr, _ = roc_curve(y, sur[s]); row = tab.set_index("feature").loc[s]
    ax.plot(fpr, tpr, label=f"{s}: {row.auc:.2f} [{row.auc_lo:.2f}, {row.auc_hi:.2f}]")
ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set(xlabel="false positive rate", ylabel="true positive rate"); ax.legend(fontsize=7)
plt.show()

# %%
# Per topic and per generator
cat_rows = []
for cat, d in sur.groupby("topic"):
    if d.label.nunique() == 2:
        for s in ["jepa_max", "jepa_mean", "jepa_cos_mean"]:
            p, lo, hi = ST.bootstrap_ci(ST.auc, (d.label == "fake").astype(int).to_numpy(), d[s].to_numpy(), ST.ci_groups(d), N_BOOT // 2)
            cat_rows.append({"topic": cat, "score": s, "auc": p, "lo": lo, "hi": hi, "n": len(d)})
display(pd.DataFrame(cat_rows).round(3))
real_s = sur[sur.label == "real"]
gen_rows = []
for g, d in sur[sur.label == "fake"].groupby("generator"):
    dd = pd.concat([real_s, d])
    gen_rows.append({"generator": g, "n": len(d), "auc_max": ST.auc((dd.label == "fake").astype(int), dd.jepa_max),
                     "auc_mean": ST.auc((dd.label == "fake").astype(int), dd.jepa_mean)})
display(pd.DataFrame(gen_rows).round(3))

# %% [markdown]
# ### 5c · Noise floor: take 1 vs take 2 of the same real scene

# %%
rs = sur[sur.source == "physics_iq"].pivot_table(index=["pair_id", "perspective"], columns="take_num", values=["jepa_max", "jepa_mean"])
if rs.shape[0]:
    noise = (rs[("jepa_max", 1.0)] - rs[("jepa_max", 2.0)]).abs()
    gap = np.abs(sur[sur.label == "fake"].jepa_max.median() - sur[sur.label == "real"].jepa_max.median())
    print(f"median |take1 − take2| of max surprise: {noise.median():.4f} over {noise.notna().sum()} pairs; "
          f"real-vs-fake median gap: {gap:.4f}")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.scatter(rs[("jepa_max", 1.0)], rs[("jepa_max", 2.0)], color=viz.REAL_C)
    lim = [rs.min().min(), rs.max().max()]; ax.plot(lim, lim, "k:")
    ax.set(xlabel="take 1 max surprise", ylabel="take 2 max surprise", title="real vs real"); plt.show()

# %% [markdown]
# ## 6 · Sensitivity: are the conclusions stable across settings?
#
# We cannot vary the window much in the 14-frame common view.
# So the sweep runs in the **native view** (16 fps, 5 s) on real Physics-IQ clips, and the "positives" are the
# manipulated controls. The question is: *how reliably does surprise rank a clip below its own broken versions, and does that depend on the settings?*
# When your own matched fakes exist in `data/generated_matched/`, they join the sweep automatically.

# %%
GRID = [J.SurpriseCfg(MODEL, 8, 8, 8), J.SurpriseCfg(MODEL, 16, 8, 8), J.SurpriseCfg(MODEL, 8, 4, 4),
        J.SurpriseCfg(MODEL, 8, 16, 8), J.SurpriseCfg(MODEL, 8, 8, 8, frame_step=2)]
if QUICK:
    GRID = GRID[:2]
sens_df = pd.read_csv(C.MANIFEST)
sens_df = sens_df[sens_df.source.isin(["physics_iq", "self_generated"]) & (sens_df.topic != "other")]
sens_df = sens_df.sample(frac=1, random_state=0).groupby("topic").head(1 if QUICK else 6)
sens = []
for cfg in GRID:
    s = J.surprise_for_manifest(sens_df, cfg, FT.NATIVE)
    s = sens_df[["clip_id", "label", "group"]].merge(s, on="clip_id")
    row = {"cfg": cfg.tag()}
    for c in ["reversed", "vflip", "shuffled"]:
        row[f"P(orig < {c})"] = float((s[f"jepa_ratio_{c}"] < 1).mean())
    if s.label.nunique() == 2:
        row["AUC real-vs-fake"] = ST.auc((s.label == "fake").astype(int), s.jepa_max)
    sens.append(row)
sens = pd.DataFrame(sens)
display(sens.round(3))
sens.set_index("cfg")[[c for c in sens.columns if c.startswith("P(")]].plot.bar(figsize=(9, 3), rot=20)
plt.ylabel("fraction of real clips with\noriginal less surprising"); plt.axhline(0.5, color="k", ls=":"); plt.ylim(0, 1); plt.show()

# %% [markdown]
# ## 7 · The suspicious clip (from notebook 00)

# %%
import json
susp = json.loads((C.OUTPUTS / "suspicious.json").read_text())["row"]
sframes = data.load_video(C.ROOT / susp["path"])
sres = {k: J.surprise_for_frames(J.make_control(sframes, k), CFG_NATIVE) for k in J.CONTROLS}
fig, ax = plt.subplots(figsize=(9, 3))
for k, r in sres.items():
    ax.plot(r["t"] / susp["fps"], r["curve"], "o-", color=colors[k], label=f"{k} (max {r['max']:.3f})")
ax.set(xlabel="s", ylabel="surprise", title=f"suspicious clip: {os.path.basename(susp['src_path'])}"); ax.legend(fontsize=8); plt.show()
print({f"original / {k}": round(sres['original']['max'] / sres[k]['max'], 3) for k in ['reversed', 'vflip', 'shuffled']})
p, _ = heatmap_video(sframes, CFG_NATIVE, OUT / "heatmap_suspicious.mp4", fps=susp["fps"])
display(viz.gif_from_video(p, width=320))

# %% [markdown]
# ## Caveats
#
# * **The surprise differences here are small**, a few percent of the score, and near-static scenes are easy to predict whatever their physics.
# * **vflip is not always more surprising.** Tabletop scenes have little motion, so a flipped *picture* can be as predictable as the original.
# * **The common view gives only 2 windows per clip.** Max and mean are then nearly the same statistic.
# * **Format still confounds.** Low-resolution, low-fps web fakes are easy or hard to predict for reasons unrelated to physics. Compare with the sharpness row.
# * **Heatmaps show prediction error, not manipulation.**
