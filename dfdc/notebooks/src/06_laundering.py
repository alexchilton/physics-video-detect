# %% [markdown]
# # DFDC 06 · Laundering: does a re-upload defeat the detector?
#
# **The problem.** Nobody posts a deepfake as the file it was made in. It is re-encoded by every platform, shrunk for messengers, sometimes filmed off a screen.
# Each step removes fine detail, and fine detail is what a face-swap detector looks at.
# So what a buyer of a detector needs to know is not "AUC on the benchmark" but "AUC after the file has been through WhatsApp".
#
# | section | question |
# |---|---|
# | 0 | The videos and the nine "laundering" recipes |
# | 1 | What each recipe does to the file (bitrate, sharpness, difference to the source) |
# | 2 | The DFDC winner after each recipe: AUC per method |
# | 3 | Does laundering move real videos too? (false alarms at a fixed threshold) |
# | 4 | Lessons |
#
# **Detector.** The DFDC 1st-place EfficientNet-B7 (notebooks 03-04), unchanged. We use the FF++ methods it catches on clean c23 (notebook 04): Deepfakes (AUC 0.969) and FaceSwap (0.937), plus FaceShifter (0.769).
# A recipe that cannot hurt a detector that already fails tells us nothing, so re-enactment methods are left out.
#
# **Data rules.** FF++ shows real people; no face is displayed here, only numbers.

# %%
import os
import subprocess
import tempfile
from pathlib import Path

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_TARGETS = 8 if QUICK else 40        # FF++ targets: each brings its original and one fake per method
N_FRAMES = 16
N_BOOT = 300 if QUICK else 2000
METHODS = ["Deepfakes", "FaceSwap", "FaceShifter"]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from tqdm.auto import tqdm

from pvd import config as C, dfdc as D, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "dfdc06"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = C.CACHE / "launder"; CACHE.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0 · The videos and the recipes
#
# Every recipe is one ffmpeg filter chain applied to the first 12 s of the c23 file, re-encoded with H.264 (all recipes, including "none", use the same 12 s, so the same frames are sampled). The source is already c23 (light H.264), so "none" is the notebook 04 condition.
#
# | recipe | what it imitates | ffmpeg |
# |---|---|---|
# | none | the benchmark file | stream copy (no re-encode) |
# | crf30 | a platform re-encode | CRF 30 |
# | crf40 | a bad re-encode | CRF 40 |
# | 360p | a small upload | short side 360, CRF 23 |
# | 240p | a thumbnail-size copy | short side 240, CRF 23 |
# | blur | a soft lens or a "beauty" filter | Gaussian blur σ 1.5, CRF 23 |
# | messenger | a WhatsApp-style forward | short side 480, CRF 32 |
# | twice | forwarded twice | messenger, then messenger again |
# | screen | filmed or captured off a screen | 75% size, gamma 1.1, grain 4, CRF 28 |

# %%
RECIPES = {
    "none": ["-c:v", "copy"],
    "crf30": ["-c:v", "libx264", "-crf", "30"],
    "crf40": ["-c:v", "libx264", "-crf", "40"],
    "360p": ["-vf", "scale=-2:360", "-c:v", "libx264", "-crf", "23"],
    "240p": ["-vf", "scale=-2:240", "-c:v", "libx264", "-crf", "23"],
    "blur": ["-vf", "gblur=sigma=1.5", "-c:v", "libx264", "-crf", "23"],
    "messenger": ["-vf", "scale=-2:480", "-c:v", "libx264", "-crf", "32"],
    "twice": "messenger2",
    "screen": ["-vf", "scale=trunc(iw*0.75/2)*2:-2,eq=gamma=1.1,noise=alls=4:allf=t", "-c:v", "libx264", "-crf", "28"],
}


def launder(src: str, recipe: str, dst: Path) -> Path:
    spec = RECIPES[recipe]
    if spec == "messenger2":
        mid = dst.with_name("mid_" + dst.name)
        launder(src, "messenger", mid)
        launder(str(mid), "messenger", dst)
        mid.unlink()
        return dst
    pix = [] if "copy" in spec else ["-pix_fmt", "yuv420p"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-t", "12", "-an", *spec, *pix, str(dst)], check=True)
    return dst


ff = D.ffpp_rows("c23", N_TARGETS)
ff = ff[ff.method.isin(["original"] + METHODS)].reset_index(drop=True)
display(ff.groupby("method").size().rename("videos").to_frame())
print(f"{len(ff)} videos x {len(RECIPES)} recipes = {len(ff) * len(RECIPES)} scorings")

# %% [markdown]
# ## 1 · What each recipe does to the file
#
# On one original video (numbers only): kilobits per second, sharpness (variance of the Laplacian of the grey frame, after scaling back to the source size) and PSNR against the same frames of the un-laundered 12 s.

# %%
import cv2

def file_stats(src: str) -> pd.DataFrame:
    rows = []
    with tempfile.TemporaryDirectory() as d:
        ref = D.read_frames(launder(src, "none", Path(d) / "ref.mp4"), 8)[0]     # the same 12 s, same frames
        for rec in RECIPES:
            p = launder(src, rec, Path(d) / f"{rec}.mp4")
            fr = D.read_frames(p, 8)[0]
            dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                       capture_output=True, text=True).stdout)
            kbps = p.stat().st_size * 8 / 1000 / dur
            up = [cv2.resize(f, (ref.shape[2], ref.shape[1]), interpolation=cv2.INTER_CUBIC) for f in fr]
            sharp = np.mean([cv2.Laplacian(cv2.cvtColor(u, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for u in up])
            mse = np.mean([(u.astype(float) - r.astype(float)) ** 2 for u, r in zip(up, ref)])
            rows.append({"recipe": rec, "kbit/s": kbps, "height": fr.shape[1], "sharpness": sharp,
                         "PSNR vs source (dB)": 10 * np.log10(255 ** 2 / mse) if mse > 0 else np.inf})
    return pd.DataFrame(rows).set_index("recipe")

fs = file_stats(ff[ff.method == "original"].path.iloc[0])
display(fs.round(1))

# %% [markdown]
# **What it looks like.** For one frame of the same original: how much each recipe changed every pixel (|laundered − none|, averaged over colour, scaled back to the source size; bright = changed).
# A difference map, not the frame itself: it shows where the damage goes without showing the person.
# Every re-encode hits **edges** hardest (the outline of the head, the hair, the on-screen text) and leaves flat areas alone; `screen` adds grain everywhere.
# The face boundary is where a face-swap detector looks for the seam, so laundering damages exactly its evidence.

# %%
def diff_maps(src: str) -> dict:
    out = {}
    with tempfile.TemporaryDirectory() as d:
        ref = D.read_frames(launder(src, "none", Path(d) / "ref.mp4"), 8)[0]
        H, W = ref.shape[1:3]; r0 = ref[4].astype(float)
        for rec in list(RECIPES)[1:]:
            f = D.read_frames(launder(src, rec, Path(d) / f"{rec}.mp4"), 8)[0][4]
            out[rec] = np.abs(cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC).astype(float) - r0).mean(-1)
    return out

dm = diff_maps(ff[ff.method == "original"].path.iloc[0])
fig, axs = plt.subplots(2, 4, figsize=(15, 6))
for a, (rec, m) in zip(axs.flat, dm.items()):
    a.imshow(m, cmap="magma", vmin=0, vmax=30); a.set_title(f"{rec}: mean change {m.mean():.1f} grey levels", fontsize=9); a.axis("off")
plt.suptitle("Where each laundering recipe changes the frame (|laundered - none|, 0 to 30 grey levels)", y=1.0); plt.tight_layout()
plt.savefig(OUT / "recipe_diff_maps.png", dpi=110); plt.show()

# %% [markdown]
# ## 2 · The winner after each recipe
#
# For every video and recipe: launder, find the face in 16 frames, score the crops with the B7, aggregate with the winner's rule (as in 04).
# Per-frame scores are cached; the laundered video is deleted at once.
# AUC per method = that method's laundered fakes against the originals laundered **the same way** (both went through the same platform), CI over target videos.

# %%
model = D.load_winner()


def score(row, recipe: str) -> float:
    f = CACHE / recipe / f"{row['name']}.npy"
    if f.exists():
        fp = np.load(f)
    else:
        with tempfile.TemporaryDirectory() as d:
            p = launder(row["path"], recipe, Path(d) / "v.mp4")
            crops = D.extract_video(p, N_FRAMES)["crops"]
        fp = D.winner_predict(model, crops)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, fp)
    return D.agg_confident(fp) if len(fp) else np.nan


sc = []
for rec in RECIPES:
    for r in tqdm(ff.to_dict("records"), desc=rec):
        sc.append({**r, "recipe": rec, "p": score(r, rec)})
sc = pd.DataFrame(sc)
print(f"no face found: {sc.p.isna().sum()} of {len(sc)} scorings")

rows = []
for rec in RECIPES:
    d = sc[sc.recipe == rec]
    for m in METHODS:
        t = d[d.method.isin(["original", m])].dropna(subset=["p"])
        a, lo, hi = ST.bootstrap_ci(ST.auc, t.label.values, t.p.values, t.group.values, N_BOOT)
        rows.append({"recipe": rec, "method": m, "AUC": a, "lo": lo, "hi": hi})
auc = pd.DataFrame(rows)
tab = auc.pivot(index="recipe", columns="method", values="AUC").loc[list(RECIPES)][METHODS]
display(tab.round(3))

# %%
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(RECIPES))
for i, m in enumerate(METHODS):
    a = auc[auc.method == m].set_index("recipe").loc[list(RECIPES)]
    ax.errorbar(x + (i - 1) * 0.2, a.AUC, yerr=[a.AUC - a.lo, a.hi - a.AUC], fmt="o", capsize=3, label=m)
ax.axhline(0.5, color="tab:red", ls=":", label="chance")
ax.set(xticks=x, xticklabels=list(RECIPES), ylabel="AUC (laundered fakes vs laundered originals)", ylim=(0.3, 1.02),
       title="DFDC winner after laundering, FF++ c23")
ax.legend(loc="lower left", fontsize=8); plt.tight_layout(); plt.savefig(OUT / "auc_by_recipe.png", dpi=120); plt.show()

# %% [markdown]
# ## 3 · Does laundering move real videos too?
#
# AUC only ranks. A deployed detector has a fixed threshold, chosen on clean files. If laundering shifts *every* score, real videos start to cross it (false alarms) or fakes fall below it (misses), even when the ranking survives.
# Threshold here: 0.5, the winner's own.

# %%
rows = []
for rec in RECIPES:
    d = sc[sc.recipe == rec]
    rows.append({"recipe": rec, "real called fake": (d[d.method == "original"].p > 0.5).mean(),
                 **{f"{m} caught": (d[d.method == m].p > 0.5).mean() for m in METHODS},
                 "median P(fake), real": d[d.method == "original"].p.median()})
thr = pd.DataFrame(rows).set_index("recipe")
display(thr.round(3))

# %% [markdown]
# ## 4 · Lessons
#
# Written from the full run (`PVD_QUICK=0`: 40 FF++ targets, 160 videos, 9 recipes, 1,440 scorings, every one with a face found). The cell below prints this run's numbers.
# With 40 real and 40 fake videos per cell, a catch rate has a 95% interval of about ±15 points; read the large moves only.
#
# 1. **The ranking mostly survives an ordinary re-upload.** Deepfakes stays at AUC 0.90-0.94 after CRF 30, 360p, 240p, a messenger forward, two forwards or a screen capture (clean: 0.950, CI 0.90-0.99); FaceSwap at 0.85-0.92 (clean 0.966).
# 2. **Heavy compression and blur do the damage.** CRF 40 (60 kbit/s): Deepfakes 0.862, FaceSwap 0.846. Blur σ 1.5: FaceSwap 0.791 (0.68-0.88), the only recipe whose interval leaves the clean one behind entirely.
# 3. **The fixed threshold breaks before the ranking does.** At the winner's 0.5, clean Deepfakes and FaceSwap are caught 90% of the time. After one messenger forward: 78% and 75%; two forwards: 73% and 68%; 240p: 78% and 55%; CRF 40: 65% and 50%.
#    The fakes' scores slide down towards the real ones. An operator who tuned the threshold on clean files misses a quarter to a half of the laundered fakes without any warning in the AUC.
# 4. **Blur moves the real videos instead.** Blur sends 32.5% of real videos over 0.5 (clean 10%) and raises the median real score from 0.02 to 0.10, while FaceShifter "detection" goes up (35% to 53%). A blurred face looks like a blended face to this model: blur makes everything look more fake.
# 5. **FaceShifter was weak to begin with** (0.725) and every recipe leaves it in 0.67-0.79; the swaps that the winner catches well are the ones laundering can take from it.
#
# **So:** quote a detector's numbers after the channel it will be used on (messenger, platform, screen), and set its threshold on real files that went through the same channel.
# **Not measured here:** a learned laundering (e.g. a denoiser or super-resolution after compression), audio, and the other detectors in this repository (V-JEPA probe, CLIP probe).

# %%
print(fs.round(1).to_string())
print(auc.round(3).to_string(index=False))
print(thr.round(3).to_string())
