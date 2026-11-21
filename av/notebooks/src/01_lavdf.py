# %% [markdown]
# # AV 01 · LAV-DF: a few words changed, and does the mouth still match the sound?
#
# **The problem.** The most damaging fake is not a new face but a real person saying one word they never said: "I *did* sign it" instead of "I *didn't* sign it".
# LAV-DF (Cai et al., DICTA 2022, "Do you really mean that?") builds exactly that: it takes a real talking-head clip, swaps a few words of the transcript for words that flip the meaning,
# and replaces the audio and/or the mouth only for those words. Everything else is the real clip.
#
# | section | question |
# |---|---|
# | 0 | What is in LAV-DF? Four classes, and where the fake part sits in time |
# | 1 | What does the file itself give away? (length and bitrate, no model) |
# | 2 | Lip-sync from scratch: does the mouth follow the loudness in a real clip? (positive and negative control) |
# | 3 | Inside the replaced words: does the sync break, and for which kind of fake? |
# | 4 | Can the sync signal find *where* the fake is, and *which* videos are fake? |
# | 5 | Lessons |
#
# **Data rules.** LAV-DF is built on VoxCeleb2: real people, licensed for non-commercial research. No face is displayed in this notebook; only signals and numbers.

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_PER_KIND = 40 if QUICK else 500     # test videos per class for sections 2-4
N_JOBS = 4
N_BOOT = 300 if QUICK else 2000
LAG = 1                               # frames by which the sound follows the mouth (measured in section 2)
WIN = 15                              # frames (0.6 s) in the sliding sync window: about one fake segment

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from joblib import Parallel, delayed

from pvd import config as C, lavdf as L, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "av01"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = C.CACHE / "lavdf"; CACHE.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0 · The data
#
# The test split has 26,100 clips of 224 × 224 face crops at 25 fps with 16 kHz mono audio. Each fake names the real clip it was made from (`original`), so a real clip and its fakes form one **group**; every confidence interval below resamples groups.
#
# | class | what was replaced for the changed words |
# |---|---|
# | real | nothing |
# | audio-only | the audio (synthesised speech in the speaker's voice); the mouth is the original |
# | video-only | the mouth (re-rendered lip-sync); the audio is the original |
# | both | audio and mouth |
#
# | column | meaning |
# |---|---|
# | `fake_periods` | list of [start, end] seconds that were replaced |
# | `fake_s` | their total length |
# | `duration` | clip length in seconds |
# | `bytes_per_s` | file size / duration |
# | `group` | the real clip it comes from |

# %%
df = L.rows("test")
display(df.kind.value_counts().rename("videos").to_frame())
display(df[["file", "kind", "duration", "fake_periods", "fake_s", "bytes_per_s", "group"]].iloc[[0, 1, 2, 3]])
fk = df[df.label == 1]
print(f"fake segments per fake video: median {fk.n_fakes.median():.0f}, max {fk.n_fakes.max()}")
seg = np.concatenate([[b - a for a, b in ps] for ps in fk.fake_periods])
print(f"segment length: median {np.median(seg):.2f} s (10-90%: {np.percentile(seg, 10):.2f}-{np.percentile(seg, 90):.2f} s); "
      f"share of a fake video that is fake: median {(fk.fake_s / fk.duration).median():.1%}")

# %%
fig, ax = plt.subplots(figsize=(12, 2.8))
for i, r in enumerate(fk.sample(12, random_state=0).itertuples()):
    ax.barh(i, r.duration, color="#cbd5e0", height=0.6)
    for a, b in r.fake_periods:
        ax.barh(i, b - a, left=a, color={"audio-only": "tab:blue", "video-only": "tab:orange", "both": "tab:red"}[r.kind], height=0.6)
ax.set(xlabel="seconds", yticks=[], title="12 fake clips: grey = real, colour = replaced words (blue audio-only, orange video-only, red both)")
plt.tight_layout(); plt.savefig(OUT / "timelines.png", dpi=120); plt.show()

# %% [markdown]
# ## 1 · What does the file give away?
#
# Replacing "didn't" by "did" changes how long the sentence takes. So before any model: does the clip **length** separate real from fake? And the **bitrate**?
# A fair comparison then removes the length: real and fake clips matched in duration (0.2 s bins, equal counts per bin).

# %%
def auc_ci(y, s, g):
    return ST.bootstrap_ci(ST.auc, y, s, g, n_boot=N_BOOT)

rows = []
for kind in ["audio-only", "video-only", "both", "all fakes"]:
    d = df[(df.kind == "real") | ((df.kind == kind) if kind != "all fakes" else (df.label == 1))]
    for feat, sign in [("duration", 1), ("bytes_per_s", -1)]:
        a, lo, hi = auc_ci(d.label.values, sign * d[feat].values, d.group.values)
        rows.append({"fakes": kind, "feature": feat + (" (lower = fake)" if sign < 0 else ""), "AUC": a, "lo": lo, "hi": hi})
leak = pd.DataFrame(rows)
display(leak.pivot(index="fakes", columns="feature", values="AUC").round(3))

# duration-matched
df["dbin"] = (df.duration / 0.2).round().astype(int)
cnt = df.groupby(["dbin", "label"]).size().unstack(fill_value=0)
keep = []
for b, r in cnt.iterrows():
    k = min(r.get(0, 0), r.get(1, 0))
    if k:
        keep += [df[(df.dbin == b) & (df.label == lab)].sample(k, random_state=0) for lab in (0, 1)]
dm = pd.concat(keep)
a_d = ST.auc(dm.label, dm.duration)
a_b, lo_b, hi_b = auc_ci(dm.label.values, -dm.bytes_per_s.values, dm.group.values)
print(f"duration-matched set: {len(dm)} clips; duration AUC {a_d:.3f} (should be ~0.5); bitrate AUC {a_b:.3f} ({lo_b:.3f}-{hi_b:.3f})")

# %% [markdown]
# ## 2 · Lip-sync from scratch: a positive control first
#
# The idea: when you speak, your mouth opens on loud syllables. So the **mouth opening** and the **loudness** should rise and fall together, with the sound slightly after the mouth.
#
# Two mouth signals per frame, from a small box on the face detector's two mouth corners (`pvd.lavdf.mouth`):
# **open** (share of dark pixels in the middle of the box: the open cavity) and **move** (how much the box changed since the last frame).
# Loudness is the log RMS of the audio in each 40 ms frame. Both are smoothed over 5 frames.
#
# The **positive control**: on real clips, the correlation between mouth and loudness should peak at a small lag.
# The **negative control**: the same clip's mouth against *another* clip's audio should give a flat curve near 0.

# %%
viz.pipeline_diagram([("clip", "224 px, 25 fps"), ("mouth box", "on 2 mouth corners"), ("open / move", "per frame"),
                      ("loudness", "log RMS per 40 ms"), ("correlate", "at lags -8..+8")],
                     title="Lip-sync from scratch", width=2.4)
plt.savefig(OUT / "pipeline.png", dpi=120, bbox_inches="tight"); plt.show()


def signals(r) -> dict:
    f = CACHE / f"{r['file'].replace('/', '_')}.npz"
    if f.exists():
        z = np.load(f); return {k: z[k] for k in z.files}
    m = L.mouth(r["path"]); n = len(m["open"])
    out = {"open": m["open"], "move": m["move"], "loud": L.loudness(L.audio(r["path"]), n)}
    np.savez(f, **out)
    return out


sample = pd.concat([g.sample(N_PER_KIND, random_state=0) for _, g in df.groupby("kind")]).reset_index(drop=True)
sig = Parallel(n_jobs=N_JOBS)(delayed(signals)(r) for r in sample.to_dict("records"))
print(f"{len(sig)} clips; frames per clip: median {np.median([len(s['loud']) for s in sig]):.0f}")

# %%
real_idx = np.flatnonzero(sample.kind == "real")
rng = np.random.default_rng(0)
other = rng.permutation(real_idx)
lags = np.arange(-8, 9)
curves = {}
for k in ["open", "move"]:
    same = np.array([L.lag_corr(L.zs(L.smooth(sig[i][k])), L.zs(L.smooth(sig[i]["loud"])), 8) for i in real_idx])
    shuf = []
    for i, j in zip(real_idx, other):
        n = min(len(sig[i][k]), len(sig[j]["loud"]))
        shuf.append(L.lag_corr(L.zs(L.smooth(sig[i][k][:n])), L.zs(L.smooth(sig[j]["loud"][:n])), 8))
    curves[k] = (np.nanmedian(same, 0), np.nanmedian(np.array(shuf), 0))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for a, k in zip(ax, curves):
    a.plot(lags * 40, curves[k][0], "o-k", label="same clip")
    a.plot(lags * 40, curves[k][1], "o-", color="grey", label="audio of another clip")
    a.axhline(0, color="grey", ls=":"); a.axvline(0, color="grey", ls=":")
    a.set(title=f"mouth '{k}' vs loudness, {len(real_idx)} real clips", xlabel="lag in ms (positive: sound after mouth)")
ax[0].set_ylabel("median correlation"); ax[0].legend()
plt.tight_layout(); plt.savefig(OUT / "sync_control.png", dpi=120); plt.show()
for k in curves:
    print(f"{k}: peak {curves[k][0].max():.3f} at lag {lags[curves[k][0].argmax()] * 40} ms; shuffled max {np.nanmax(np.abs(curves[k][1])):.3f}")

# %% [markdown]
# ## 3 · Inside the replaced words: does the sync break?
#
# For each fake clip we compare the mouth-loudness correlation **inside** its fake segments with the correlation in the rest of the **same** clip (a paired comparison: same person, camera, microphone).
# What one might predict from the class names (written before measuring; section 5 says what happened):
# * **audio-only**: new sound on the old mouth. Sync should drop.
# * **video-only**: a new mouth on the old sound. Sync should drop unless the new mouth was rendered for the old sound.
# * **both**: a new mouth rendered for the new sound. Sync should hold if the lip-sync model is good.
#
# The segments are short (median about 0.7 s = 17 frames), so each inside-correlation is noisy; the median over hundreds of clips is the measurement.

# %%
def in_out(s, periods, k):
    x, y = L.smooth(s[k]), L.smooth(s["loud"])
    y = np.r_[y[LAG:], np.full(LAG, np.nan)]
    m = L.frame_mask(periods, len(x))
    def cc(sel):
        ok = sel & np.isfinite(x) & np.isfinite(y)
        return np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() >= 8 and x[ok].std() > 0 and y[ok].std() > 0 else np.nan
    return cc(m), cc(~m)

rows = []
for i, r in sample.iterrows():
    if r.label == 0:
        continue
    for k in ["open", "move"]:
        a, b = in_out(sig[i], r.fake_periods, k)
        rows.append({"kind": r.kind, "signal": k, "inside": a, "outside": b, "group": r.group})
io = pd.DataFrame(rows).dropna()
io["sync_drop"] = io.outside - io.inside
tab = io.groupby(["signal", "kind"]).agg(clips=("sync_drop", "size"), inside=("inside", "median"), outside=("outside", "median"),
                                         sync_drop=("sync_drop", "median"), inside_lower=("sync_drop", lambda d: (d > 0).mean()))
display(tab.round(3))

fig, ax = plt.subplots(figsize=(8, 3.6))
kinds = ["audio-only", "video-only", "both"]
ax.boxplot([io[(io.signal == "move") & (io.kind == k)].sync_drop for k in kinds], tick_labels=kinds, showfliers=False)
ax.axhline(0, color="grey", ls=":")
ax.set(ylabel="sync outside - sync inside", title="Does the mouth stop following the sound inside the replaced words? ('move' signal)")
plt.tight_layout(); plt.savefig(OUT / "inside_outside.png", dpi=120); plt.show()

# %% [markdown]
# ## 4 · Can sync find where, and which?
#
# **Where.** A sliding window of 15 frames gives a sync value for every frame; a low value says "fake here".
# Inside each fake clip, the AUC of (−sync) for "this frame is in a fake segment" measures localisation; 0.5 means the window cannot point at the fake part.
# Because a fake can also be *too well* synced (section 3), a second, two-sided score uses the distance of each window's sync from the clip's median sync.
#
# **Which.** A clip-level score: the lowest sliding-window sync in the clip. AUC per fake class against the real clips.

# %%
loc_rows, clip_rows = [], []
for i, r in sample.iterrows():
    s = sig[i]
    wc = L.window_corr(L.smooth(s["move"]), L.smooth(s["loud"]), LAG, WIN)
    clip_rows.append({"kind": r.kind, "label": r.label, "group": r.group, "min_sync": np.nanmin(wc) if np.isfinite(wc).any() else np.nan,
                      "mean_sync": np.nanmean(wc) if np.isfinite(wc).any() else np.nan})
    if r.label == 1:
        m = L.frame_mask(r.fake_periods, len(wc)); ok = np.isfinite(wc)
        if m[ok].any() and (~m[ok]).any():
            dev = np.abs(wc[ok] - np.nanmedian(wc))
            loc_rows.append({"kind": r.kind, "loc_auc": ST.auc(m[ok].astype(int), -wc[ok]),
                             "loc_auc_two_sided": ST.auc(m[ok].astype(int), dev)})
loc = pd.DataFrame(loc_rows); clip = pd.DataFrame(clip_rows).dropna()
display(loc.groupby("kind")[["loc_auc", "loc_auc_two_sided"]].agg(["size", "median"]).round(3))

rows = []
for kind in kinds:
    d = clip[clip.kind.isin(["real", kind])]
    for feat in ["min_sync", "mean_sync"]:
        a, lo, hi = auc_ci(d.label.values, -d[feat].values, d.group.values)
        rows.append({"fakes": kind, "score": f"-{feat}", "AUC": a, "lo": lo, "hi": hi})
which = pd.DataFrame(rows)
display(which.round(3))

# %% [markdown]
# ## 5 · Lessons
#
# Written from the full run (`PVD_QUICK=0`: all 26,100 test clips for section 1; 500 per class for sections 2-4). The cell below prints this run's numbers.
#
# 1. **The file length gives fakes away.** Duration alone: AUC 0.632 (0.622-0.642) for all fakes, 0.643-0.649 when the audio was replaced. Replacing words with other words changes how long the sentence takes.
#    Bitrate still separates them after matching duration exactly (AUC 0.601, 0.589-0.613; duration itself is 0.501 in that set). Any detector trained on LAV-DF can learn these before it learns anything about faces or voices.
# 2. **Lip-sync from scratch works, weakly.** On real clips, mouth motion follows loudness with a peak correlation of 0.17 at 40 ms (sound after mouth); with another clip's audio the curve is flat (|r| ≤ 0.02). A positive and a negative control, both passed, but 0.17 is a weak signal per frame.
# 3. **The three fake classes break sync in three different ways (median of 500 clips each):**
#    * **both** (new mouth for new sound): sync inside the fake words is far **higher** than in the rest of the clip (0.60 vs 0.14; higher in 90% of clips). The lip-sync model ties the mouth to the sound more tightly than a real speaker does.
#    * **video-only** (new mouth, original sound): sync **drops** (−0.13 vs 0.14; lower in 63%). Caveat: 153 of 500 video-only segments are shorter than 8 frames and are left out; the row describes the longer ones.
#    * **audio-only** (new sound, original mouth): barely changes (0.08 vs 0.13; lower in 55%). Against the naive prediction; HYPOTHESIS: the replaced words are short and the TTS keeps the loudness envelope of the original words, so a crude mouth signal at 25 fps cannot see the mismatch. Not checked.
# 4. **So the direction of the anomaly matters.** A one-sided "low sync = fake" window finds video-only segments (localisation AUC 0.665) and points *away* from "both" segments (0.321). A two-sided score (distance from the clip's median sync) finds "both" (0.603) and loses video-only (0.487). Neither finds audio-only (0.50-0.51).
# 5. **As a clip-level detector, sync alone is weak:** the lowest window sync gives AUC 0.58-0.59 for every class, below the file-length shortcut (0.63). LAV-DF's own baselines use learned audio-visual features; this notebook shows which signal they can lean on, and that the file length is one of them.
#
# **Not measured here:** proper lip landmarks (mediapipe is not installed; YuNet gives only the two mouth corners), a learned sync model (SyncNet), and the train split.

# %%
print(leak.round(3).to_string(index=False))
print(f"duration-matched bitrate AUC {a_b:.3f} ({lo_b:.3f}-{hi_b:.3f})")
for k in curves:
    print(f"sync control {k}: peak {curves[k][0].max():.3f} at {lags[curves[k][0].argmax()] * 40} ms; shuffled max |r| {np.nanmax(np.abs(curves[k][1])):.3f}")
print(tab.round(3).to_string())
print(loc.groupby("kind")[["loc_auc", "loc_auc_two_sided"]].median().round(3).to_string())
print(which.round(3).to_string(index=False))
