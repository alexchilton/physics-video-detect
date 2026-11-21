# %% [markdown]
# # DFDC 01 · The challenge, the metric, and what the winners did
#
# **The problem.** In 2020, Facebook, AWS, Microsoft and Partnership on AI ran the Kaggle *Deepfake Detection Challenge* (DFDC) with a USD 1,000,000 prize pool.
# Each test item is a 10-second video of a person talking. You output one number: the probability that the video is a deepfake.
# 2,114 teams took part (the paper; Kaggle's own counter says 2,265).
#
# **Why it is worth studying.** It is the largest public test of deepfake detection ever run, with a hidden test set that included real internet videos.
# The winner reached only **65% accuracy** on that hidden set.
# The gap between what looked good during the competition and what worked at the end is the main lesson, and it applies to every detector in this repository.
#
# **What this notebook covers.**
#
# | section | question |
# |---|---|
# | 0 | What is in the data we have? |
# | 1 | How is a fake made, and where exactly is the manipulation? |
# | 2 | What does a face detector give us? |
# | 3 | How does log loss score you, and why does one confident mistake hurt so much? |
# | 4 | What happened between the public and the private leaderboard? |
# | 5 | What did the top five do? |
# | 6 | A leak in the metadata, measured on our sample |
# | 7 | Lessons |
#
# Every number about the competition comes from `dfdc/docs/winners.md`, which cites its sources. Every number about our 400 videos is computed here.

# %%
import json
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

from pvd import config as C, dfdc as D, viz
OUT = C.OUTPUTS / "dfdc01"; OUT.mkdir(parents=True, exist_ok=True)
DIAG = C.ROOT / "dfdc" / "docs" / "diagrams"
rng = np.random.default_rng(0)

# %% [markdown]
# ## 0 · The data we have
#
# Kaggle still offers two folders of the competition data (the full 470 GB training set is not on Kaggle any more):
#
# | folder | videos | labels | used here |
# |---|---|---|---|
# | `train_sample_videos` | 400 | yes, in `metadata.json` | everything below |
# | `test_videos` | 400 | no | not used (no labels) |
#
# `metadata.json` has one entry per video:
#
# | field | meaning |
# |---|---|
# | `label` | `REAL` or `FAKE` |
# | `original` | for a fake: the real video whose face was replaced |
# | `split` | always `train` here |
#
# We add `group`: for a fake, its original's name; for a real video, its own name. A fake and its original share a group.

# %%
meta = D.load_meta()
print(f"{len(meta)} videos | fake {meta.label.sum()} | real {(meta.label == 0).sum()} | groups {meta.group.nunique()}")
print(f"fakes whose original is also in the sample: {(meta.label.eq(1) & meta.original_in_sample).sum()}")
display(meta[["name", "label", "original", "group", "original_in_sample"]].head(8))
per_orig = meta[meta.label == 1].groupby("original").size()
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].bar(["real", "fake"], [(meta.label == 0).sum(), meta.label.sum()], color=[viz.REAL_C, viz.FAKE_C])
ax[0].set_title("81% of the sample is fake (the full training set: 84%)")
ax[1].hist(per_orig, bins=np.arange(0.5, per_orig.max() + 1.5), color=viz.FAKE_C)
ax[1].set(xlabel="fakes made from the same original", ylabel="originals", title="one original, several fakes")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Why the imbalance matters.** A model that always says "fake, 0.81" already beats a coin on log loss here.
# The competition's test sets were 50/50, so a model tuned to the 84% training prior is miscalibrated on test day. We come back to this in section 3.

# %% [markdown]
# ## 1 · How a fake is made
#
# DFDC hired 3,426 actors who consented to being filmed and face-swapped. A fake takes an **original** video of actor A and replaces A's face with actor B's.
# Everything else (body, room, light, camera motion, compression) stays the original's.

# %%
display(Image(filename=str(DIAG / "face_swap.png")))

# %% [markdown]
# Because everything except the face is identical, **subtracting the original from the fake shows exactly where the manipulation is**.
# Below: original, fake, and the absolute difference (amplified 4×). Bright = changed.

# %%
pairs = meta[(meta.label == 1) & meta.original_in_sample].reset_index(drop=True)
def small(path, n=40, w=480):
    import cv2
    fr, _ = D.read_frames(path, n)
    h = int(fr.shape[1] * w / fr.shape[2]) // 2 * 2
    return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in fr])
for k in range(2):
    r = pairs.iloc[k * 7]
    fa, orig = small(r.path), small(D.VIDEOS / r.original)
    n = min(len(fa), len(orig))
    diff = np.clip(np.abs(fa[:n].astype(int) - orig[:n].astype(int)) * 4, 0, 255).astype(np.uint8)
    display(viz.gif(viz.side_by_side([orig[:n], fa[:n], diff], ["original", "fake", "|fake - original| x4"], height=200),
                    OUT / f"swap_{k}.gif", fps=8, width=900))

# %% [markdown]
# **What to notice.**
# * Outside the face the difference is faint grain everywhere: the fake was re-encoded, so every pixel moved a little.
# * Inside the face it is strong: the swap changed skin, eyes and mouth, and often a soft rim where the new face was blended in.
# * This is a free ground truth for *where* a fake is fake. In notebook 02 we use it to test whether Grad-CAM points at the right place.
#
# **Measured over all 58 pairs**, two ways, because they disagree:
# * the share of the *total* difference inside the face box (30% margin), and
# * the share of *strong* differences (pixels changed by more than 60 grey levels summed over R, G, B) inside the box.

# %%
import cv2
inside_frac = []
for r in pairs.itertuples():
    fr_f, idx = D.read_frames(r.path, 4); fr_o, _ = D.read_frames(D.VIDEOS / r.original, 4)
    for a, b in zip(fr_f, fr_o):
        faces = D.detect(b)
        if not len(faces) or a.shape != b.shape:
            continue
        d = np.abs(a.astype(int) - b.astype(int)).sum(-1).astype(float)
        x, y, w, h = faces[0, :4]; m = 0.3
        x0, y0 = int(max(0, x - m * w)), int(max(0, y - m * h)); x1, y1 = int(x + w * (1 + m)), int(y + h * (1 + m))
        box = np.zeros_like(d, bool); box[y0:y1, x0:x1] = True
        strong = d > 60
        inside_frac.append({"video": r.name, "diff_in_face_box": d[box].sum() / (d.sum() + 1e-9), "box_area_frac": box.mean(),
                            "strong_in_face_box": strong[box].sum() / max(1, strong.sum())})
inside = pd.DataFrame(inside_frac)
print(f"{len(inside)} frames from {inside.video.nunique()} pairs; the face box covers a median {100 * inside.box_area_frac.median():.1f}% of the frame")
print(f"  share of the TOTAL difference inside the box:  median {100 * inside.diff_in_face_box.median():.0f}%")
print(f"  share of STRONG differences inside the box:    median {100 * inside.strong_in_face_box.median():.0f}%")

# %% [markdown]
# **Why the two numbers differ.** Re-encoding noise is tiny per pixel but covers the whole frame, so summed up it outweighs the face.
# The swap itself is strong and local. A detector that looks at the whole frame mostly sees the noise; one that looks at the face crop sees the swap.
# This is also why the 1st-place solution needed the *original's* face box for a fair crop: the manipulated region is a few percent of the image.

# %% [markdown]
# ## 2 · Faces and landmarks
#
# Every top solution started the same way: find the face, crop it with a margin, and classify the crop. Background pixels carry no signal (they are the original's), so they only add noise.
# We use OpenCV's YuNet detector: it returns a box, a confidence, and five landmarks (eyes, nose tip, mouth corners). The 1st-place solution used MTCNN, which returns the same.
# Crops: 30% margin on each side, resized to 380 × 380, as in 1st place.

# %%
ex = meta.sample(6, random_state=1)
fig, axs = plt.subplots(1, 6, figsize=(16, 3))
for a, r in zip(axs, ex.itertuples()):
    d = D.cached_faces(r.name, r.path)
    if len(d["crops"]):
        a.imshow(d["crops"][0]); a.scatter(*d["landmarks"][0].T, c=["c", "c", "y", "m", "m"], s=18)
    a.set_title(f"{'FAKE' if r.label else 'REAL'} · {len(d['crops'])}/32 frames with a face", fontsize=8); a.axis("off")
plt.suptitle("face crops with the 5 landmarks (cyan eyes, yellow nose, magenta mouth)"); plt.tight_layout(); plt.show()
nf = pd.Series({r.name: len(D.cached_faces(r.name, r.path)["crops"]) for r in meta.itertuples()})
print(f"faces found: median {nf.median():.0f} of 32 frames; videos with no face at all: {(nf == 0).sum()}; with < 16: {(nf < 16).sum()}")

# %% [markdown]
# **Can you see the fake?** Usually not, at this size. The swaps are good enough that a human glance fails; the detector has to find statistical traces.

# %% [markdown]
# ## 3 · The metric: log loss, by example
#
# Log loss for one video with true label y (1 = fake) and predicted probability p:
#
# $$\text{loss} = -\big[y \log p + (1-y)\log(1-p)\big]$$
#
# Averaged over all test videos. **Lower is better.** Rather than reading the formula, look at what it does to single predictions:

# %%
cases = [("not sure", 0.5, 1), ("fairly sure, right", 0.8, 1), ("very sure, right", 0.99, 1), ("fairly sure, WRONG", 0.8, 0),
         ("very sure, WRONG", 0.99, 0), ("certain, WRONG", 0.9999, 0)]
display(pd.DataFrame([{"prediction": c, "P(fake)": p, "truth": "fake" if y else "real", "log loss": D.log_loss([y], [p])} for c, p, y in cases]).round(3))
p = np.linspace(0.001, 0.999, 400)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
ax[0].plot(p, -np.log(p), label="truth = fake", color=viz.FAKE_C); ax[0].plot(p, -np.log(1 - p), label="truth = real", color=viz.REAL_C)
ax[0].axhline(np.log(2), ls=":", color="k"); ax[0].text(0.02, np.log(2) + 0.1, "always 0.5 = ln 2 = 0.693", fontsize=8)
ax[0].set(xlabel="predicted P(fake)", ylabel="loss", ylim=(0, 7), title="the loss explodes for confident mistakes"); ax[0].legend()

# A detector that is right 90% of the time, simulated: how should it report its confidence?
y = rng.integers(0, 2, 10000); correct = rng.random(10000) < 0.9
confs = np.linspace(0.51, 0.999, 60)
ll = [D.log_loss(y, np.where(correct == (y == 1), conf, 1 - conf)) for conf in confs]
ax[1].plot(confs, ll, color="k"); ax[1].axvline(0.9, ls=":", color="#2f855a")
ax[1].set(xlabel="confidence it reports for every answer", ylabel="mean log loss", title="a detector that is right 90% of the time")
ax[1].text(0.905, max(ll) * 0.8, "best: report 0.9,\nits true accuracy", fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What this teaches.**
# * One "certain and wrong" answer (0.9999 on a real video) costs 9.2, as much as about 90 "not sure" answers.
# * The best confidence to report is your true accuracy (right panel: minimum at 0.9). Over-confidence is punished, under-confidence too, but less.
# * So every winner either **clipped** probabilities (3rd place: to [0.01, 0.99]), **smoothed labels** in training (1st place: 0.01), or squeezed extreme outputs (4th place).
#
# The clip in numbers: a model with 2% "certain and wrong" answers.

# %%
y = rng.integers(0, 2, 5000)
p_raw = np.where(rng.random(5000) < 0.98, np.where(y == 1, 0.97, 0.03), np.where(y == 1, 1e-6, 1 - 1e-6))
display(pd.DataFrame([{"clip to": f"[{c}, {1 - c}]" if c else "none", "log loss": D.log_loss(y, np.clip(p_raw, c, 1 - c) if c else p_raw)}
                      for c in [0, 1e-4, 1e-3, 0.01, 0.05]]).round(4))

# %% [markdown]
# ## 4 · The shake-up: public versus private leaderboard
#
# Kaggle shows a **public** leaderboard during the competition, scored on part of the test data. The prize goes by the **private** leaderboard, scored at the end on hidden data.
# In DFDC the two test sets were very different:
#
# | | public test set | private test set |
# |---|---|---|
# | videos | 4,000 | 10,000 |
# | source | DFDC actors not seen in training | half DFDC-style (new actors, new filters: dog, flower crown, greyscale), **half real internet video** |
# | fake share | 50% | 50% |

# %%
top = pd.DataFrame({"team": ["Selim Seferbekov", "\\WM/", "NtechLab", "Eighteen years old", "The Medics"],
                    "private rank": [1, 2, 3, 4, 5], "public rank": [4, 37, 6, 10, 17],
                    "private log loss": [0.42798, 0.42842, 0.43452, 0.43476, 0.43711]})
display(top)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for r in top.itertuples():
    ax[0].plot([0, 1], [r._3, r._2], "o-", color="#4a5568"); ax[0].text(1.03, r._2, r.team, va="center", fontsize=8)
ax[0].set_xticks([0, 1], ["public rank", "private rank"]); ax[0].invert_yaxis(); ax[0].set_xlim(-0.2, 1.6)
ax[0].set_title("winners 2-5 were 37th, 6th, 10th, 17th in public")
# Paper Table 2: the private log loss split into its two halves (1st place)
ax[1].bar(["DFDC-style half", "real internet half", "overall"], [0.1983, 0.6605, 0.42798], color=["#2f855a", "#c53030", "#4a5568"])
ax[1].axhline(np.log(2), ls=":", color="k"); ax[1].text(-0.4, np.log(2) + 0.02, "coin = 0.693", fontsize=8)
ax[1].set(ylabel="log loss (1st place)", title="good on DFDC-style videos, near a coin on real internet video")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Read the right panel twice.** The winner was excellent on videos made the same way as the training data (0.198) and almost no better than a coin on real internet videos (0.66 vs 0.69).
# The overall score is roughly the average of the two. The best accuracy on the private set was 65.18%; nobody reached 70%.
#
# This is the same failure our own notebooks measure for non-face video: a detector learns the generators and the cameras it was trained on, and a new source breaks it.

# %% [markdown]
# ## 5 · What the top five did
#
# The 1st-place pipeline, step by step:

# %%
display(Image(filename=str(DIAG / "winner_pipeline.png")))

# %% [markdown]
# | place | team | backbone | frames / input | anti-overfitting trick | frame → video | temporal model? |
# |---|---|---|---|---|---|---|
# | 1 | Selim Seferbekov | EfficientNet-B7, 7 seeds | 32 frames, 380 px | black out eyes / nose / mouth; cutout of the fake-vs-original difference region | "confident strategy" | no ("complex things did not work") |
# | 2 | \WM/ | Xception + WS-DAN (attention crop and drop) | every 10th frame, 299-320 px aligned | attention *chooses* which part to drop | mean | CNN-LSTM with optical flow: "very bad", dropped |
# | 3 | NtechLab | EfficientNet-B7 + 3D conv | 7-frame clips, 224 × 192 | **mixup of each fake with its own original**, label = mixing weight | sharpen, clip [0.01, 0.99], confidence-weighted mean | 3D conv "slightly better" |
# | 4 | Eighteen years old | 7 image models + 4 SlowFast | up to 160 frames | (not documented) | thresholded mean / max / min | SlowFast in the ensemble |
# | 5 | The Medics | 7 3D CNNs + 1 2D CNN | face tracks, 64-frame chunks | 3D CutMix | mean | 3D CNNs beat CNN→RNN |
#
# **NtechLab's mixup, as a picture.** Take a fake frame and the same frame of its original. Blend them with weight t: input = (1 − t)·real + t·fake, label = t.
# Background and identity are identical in both, so the only thing that changes with t is the manipulation. The model *cannot* use the scene.

# %%
r = pairs.iloc[3]
ff, _ = D.read_frames(r.path, 2); oo, _ = D.read_frames(D.VIDEOS / r.original, 2)
face = D.detect(oo[0])[0]
cf, _ = D.crop(ff[0], face, 256); co, _ = D.crop(oo[0], face, 256)        # the ORIGINAL's box for both, as 1st place did
fig, axs = plt.subplots(1, 5, figsize=(15, 3.2))
for a, t in zip(axs, [0, 0.25, 0.5, 0.75, 1]):
    a.imshow(((1 - t) * co + t * cf).astype(np.uint8)); a.set_title(f"t = {t}  →  label {t}"); a.axis("off")
plt.suptitle("3rd place: mixup of a fake with its own original (the label is the amount of fake)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6 · A leak in the metadata, measured
#
# A public notebook during the competition (zaharch, "data leak in metadata") found that a field in the video *file header*, `display_aspect_ratio`, predicted the label on the sample data.
# A leak like that scores perfectly and means nothing: it is a fact about how the organisers encoded the files, not about faces.
# We check it on our 400 files with ffprobe.

# %%
def header(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=display_aspect_ratio,sample_aspect_ratio,codec_name,bit_rate,width,height", "-of", "json", path],
                       capture_output=True, text=True)
    return json.loads(r.stdout)["streams"][0]
hdr = pd.DataFrame([header(p) for p in meta.path]).fillna("missing")
hdr["label"] = np.where(meta.label == 1, "fake", "real")
for col in ["display_aspect_ratio", "sample_aspect_ratio", "codec_name"]:
    if col in hdr:
        display(pd.crosstab(hdr[col], hdr.label))
hdr["bit_rate"] = pd.to_numeric(hdr.bit_rate, errors="coerce")
from pvd import stats as ST
print(f"AUC of bit rate alone (fake vs real): {ST.auc((hdr.label == 'fake').astype(int), hdr.bit_rate.fillna(hdr.bit_rate.median())):.3f}")

# %% [markdown]
# **How to read this.** If a header field splits real and fake cleanly in the crosstab, any model with access to the file can cheat with it.
# The fix is the one we use in the main repository: re-encode everything the same way before the model sees it, and report a "format only" baseline next to every result.

# %% [markdown]
# ## 7 · Lessons
#
# 1. **Leakage is the first enemy.** Fakes share actor, room and camera with their original. Split by original, never by video or frame (notebook 02 measures how much a wrong split inflates the score).
# 2. **Crop to what changed.** The difference map shows the manipulation sits in the face box, a small part of the frame (section 1 measures both shares). A model that looks at the whole frame mostly sees unchanged pixels.
# 3. **Make the easy cue unavailable.** Every winner removed part of the face during training (landmark blackout, attention dropping, CutMix, mixup with the original). The model then cannot rely on one artefact.
# 4. **The metric rewards honesty about confidence.** Clip or smooth; never output 0 or 1.
# 5. **Aggregation is a model too.** How 32 frame scores become one video score changed public scores by several hundredths (1st place: 0.25 → 0.22 with the confident strategy, per its README).
# 6. **Temporal models gave little.** The winner was frame-by-frame. LSTMs failed for two of the five; 3D convolutions helped slightly.
# 7. **Public leaderboard ≠ private leaderboard.** Scores on a familiar distribution say little about a new one: 0.198 on DFDC-style fakes, 0.66 on real internet video.
# 8. **Check the file, not just the pixels.** Header fields leaked labels on the sample data.
#
# Next: notebook 02 builds a miniature version of the 1st-place pipeline on these 400 videos and measures lessons 1, 3 and 5.
