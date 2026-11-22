# %% [markdown]
# # DFDC 04 · Does the winner travel? FaceForensics++, Celeb-DF and a hidden test
#
# **The question.** Notebook 03 showed the DFDC 1st-place model is excellent on DFDC-style face swaps and blind to fully generated people.
# Between those two extremes sit the two classic academic face-forgery datasets. Does a model trained only on DFDC catch them?
#
# | section | question |
# |---|---|
# | 0 | What is in FaceForensics++ and Celeb-DF? |
# | 1 | Where does each FF++ method change the pixels? (averaged difference maps, no faces shown) |
# | 2 | How well does the DFDC winner catch each FF++ method? |
# | 3 | What does heavier compression (c23 to c40) cost? |
# | 4 | Celeb-DF v2: the "harder" swaps |
# | 5 | The FF++ hidden benchmark: one honest submission file |
#
# **Why this matters.** A detector is bought for the fakes it will meet, not the ones it was trained on.
# FF++ has five manipulation methods made by different techniques, so one dataset already holds five "unseen generators".
#
# **Data rules.** FF++ (TUM, research-only terms) and Celeb-DF v2 (Li et al., research-only terms) show real people: YouTube news presenters and celebrities.
# Following this repository's rule, no face of a real person is displayed; only averaged maps and numbers.

# %%
import json
import os
import zipfile

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_TARGETS = 10 if QUICK else 100          # FF++ target videos (each brings 1 original + 1 fake per method)
N_CELEB = 40 if QUICK else None           # Celeb-DF test videos (None = all 518)
N_BENCH = 50 if QUICK else None           # benchmark images (None = all 1,000)
N_FRAMES = 16
N_BOOT = 300 if QUICK else 2000

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from tqdm.auto import tqdm

from pvd import config as C, dfdc as D, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "dfdc04"; OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0 · The data
#
# **FaceForensics++** (Rössler et al., ICCV 2019): 1,000 YouTube videos of one person talking to the camera, and for each **method** 1,000 fakes.
# A fake named `000_003` takes target video 000 and changes the face using source video 003.
# So the fake keeps the target's background, body, camera and lighting; only the face region is manipulated.
#
# | method | family | how it works |
# |---|---|---|
# | Deepfakes | identity swap | autoencoder face swap (the original 2017 "deepfakes" code) |
# | FaceSwap | identity swap | landmark fitting and blending (graphics, no learning) |
# | FaceShifter | identity swap | GAN with occlusion handling (2020) |
# | Face2Face | expression re-enactment | the target keeps their identity; the source's expressions are rendered onto it with a 3D face model |
# | NeuralTextures | expression re-enactment | as Face2Face, but a learned neural texture renders the face |
#
# Each comes in three compression levels: raw, **c23** (H.264, light; what platforms serve) and **c40** (heavy). We use c23 and c40.
#
# **Celeb-DF v2** (Li et al., CVPR 2020): 590 real celebrity interviews plus 300 other YouTube videos, and 5,639 swaps made with an improved autoencoder that reduces the visible seams and colour mismatch of FF++ Deepfakes.
# Its official test list has 518 videos.

# %%
ff = {c: D.ffpp_rows(c, N_TARGETS) for c in ["c23", "c40"]}
display(pd.DataFrame({c: f.groupby("method").size() for c, f in ff.items()}).fillna(0).astype(int).rename_axis("videos per method"))
print("columns:", list(ff["c23"].columns))
display(ff["c23"].groupby("method").head(1)[["method", "target", "source", "label", "comp", "group"]])
celeb = D.celebdf_test_rows()
if N_CELEB:
    celeb = pd.concat([g.sample(min(len(g), N_CELEB // 2), random_state=0) for _, g in celeb.groupby("label")]).reset_index(drop=True)
display(celeb.groupby(["folder", "label"]).size().rename("videos").reset_index())
bench = sorted(D.FFPP_BENCH.glob("*.png"))[:N_BENCH]
print(f"FF++ hidden benchmark: {len(bench)} PNG frames, labels withheld by the organisers")

# %% [markdown]
# ## 1 · Where does each method change the pixels?
#
# For each fake we take the same frame numbers from the fake and from its target original, crop both with the **original's** face box, and average |fake − original| over frames and videos.
# Real faces are never shown: the map is an average over 100 people, aligned by the face box.
#
# Two numbers per method:
# * **changed area**: share of the face crop where the mean difference exceeds 10 grey levels (out of 255);
# * **mouth share**: share of the total difference inside a box around the mouth landmarks, against that box's share of the crop's area.
#
# Compression adds a small difference everywhere (both videos were re-encoded), which is why we threshold.

# %%
IDX = range(0, 300, 20)
orig = ff["c23"][ff["c23"].method == "original"].set_index("target")
maps, rows = {}, []
for m in D.FFPP_METHODS:
    acc, lm_all, stats_m = [], [], []
    for r in tqdm(ff["c23"][ff["c23"].method == m].itertuples(), desc=m, total=(ff["c23"].method == m).sum()):
        d = D.swap_difference(orig.loc[r.target, "path"], r.path, IDX)
        if d is None:
            continue
        M, lm = d["map"], d["landmarks"]
        x0, x1 = int(lm[3, 0]) - 25, int(lm[4, 0]) + 25
        y0, y1 = int(min(lm[3, 1], lm[4, 1])) - 20, int(max(lm[3, 1], lm[4, 1])) + 25
        box = np.zeros_like(M, bool); box[max(y0, 0):y1, max(x0, 0):x1] = True
        stats_m.append({"changed area": (M > 10).mean(), "mouth share": M[box].sum() / M.sum(), "mouth box area": box.mean(),
                        "mean |diff|": M.mean()})
        acc.append(M); lm_all.append(lm)
    maps[m] = (np.mean(acc, 0), np.mean(lm_all, 0))
    s = pd.DataFrame(stats_m).mean()
    rows.append({"method": m, "pairs": len(acc), **s.to_dict()})
where = pd.DataFrame(rows).set_index("method")
where["mouth share / area"] = where["mouth share"] / where["mouth box area"]
display(where.round(3))

fig, axs = plt.subplots(1, len(maps), figsize=(3.2 * len(maps), 3.4))
vmax = max(M.max() for M, _ in maps.values())
for a, (m, (M, lm)) in zip(axs, maps.items()):
    a.imshow(M, cmap="magma", vmin=0, vmax=vmax); a.scatter(lm[:, 0], lm[:, 1], s=12, c="cyan")
    a.set_title(f"{m}\nchanged area {where.loc[m, 'changed area']:.0%}", fontsize=9); a.axis("off")
fig.suptitle("mean |fake − original| in the original's face box (cyan = mean landmarks)", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "difference_maps.png", dpi=120); plt.show()

# %% [markdown]
# ## 1b · One person, five fakes
#
# The same frame of **one** FF++ target video: the original and the five fakes made from it (all with the same source video B), each cropped with the original's face box.
# Row 2 is |fake − original|: bright = changed. This person is a YouTube presenter from FF++, shown once for teaching under the dataset's research terms; no other real faces appear in this notebook.

# %%
from IPython.display import Image as IPImage
display(IPImage(filename=str(C.ROOT / "dfdc/docs/diagrams/ffpp_methods.png")))   # an output, so GitHub shows it

# %%
EX_IDX = list(range(0, 192, 12))           # 16 frames, about 6 s at 30 fps


def first_complete_target():
    c23 = ff["c23"]
    for t in sorted(orig.index):
        paths = [orig.loc[t, "path"]] + [c23[(c23.method == m) & (c23.target == t)].path.iloc[0]
                                         for m in D.FFPP_METHODS if ((c23.method == m) & (c23.target == t)).any()]
        if len(paths) != 1 + len(D.FFPP_METHODS):
            continue
        frames = [D.read_frames_at(p, EX_IDX) for p in paths]
        if len({f.shape for f in frames}) == 1 and len(frames[0]) == len(EX_IDX):
            return t, frames
    raise RuntimeError("no target with all methods and matching frames")


EX_T, EX_FR = first_complete_target()
NAMES = ["original"] + list(D.FFPP_METHODS)
print(f"target video {EX_T}; source video {ff['c23'][(ff['c23'].target == EX_T) & (ff['c23'].label == 1)].source.iloc[0]}")


def crops_at(k, size=256):
    face = D.detect(EX_FR[0][k])[0]
    return [D.crop(fr[k], face, size)[0] for fr in EX_FR]


def heat(d, vmax=60):
    import cv2
    return cv2.applyColorMap(np.clip(d / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[..., ::-1]


k = len(EX_IDX) // 2
cr = crops_at(k)
fig, axs = plt.subplots(2, 6, figsize=(16, 5.8))
for j, (n, c) in enumerate(zip(NAMES, cr)):
    axs[0, j].imshow(c); axs[0, j].set_title(n, fontsize=10)
    d = np.abs(c.astype(np.float32) - cr[0].astype(np.float32)).mean(-1)
    axs[1, j].imshow(d, cmap="magma", vmin=0, vmax=60)
    axs[1, j].set_title("|fake − original|" if j else "(reference)", fontsize=9)
for a in axs.ravel():
    a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "one_person_five_fakes.png", dpi=110); plt.show()

# %% [markdown]
# The same six videos over about six seconds (top: faces, bottom: difference maps). Watch where the bright pixels move.

# %%
import cv2
strip = []
for k in range(len(EX_IDX)):
    cr = crops_at(k, 160)
    top = np.concatenate(cr, 1)
    bot = np.concatenate([np.zeros_like(cr[0])] + [heat(np.abs(c.astype(np.float32) - cr[0].astype(np.float32)).mean(-1)) for c in cr[1:]], 1)
    fr = np.concatenate([top, bot], 0).copy()
    for j, n in enumerate(NAMES):
        cv2.putText(fr, n, (4 + 160 * j, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    strip.append(fr)
display(viz.gif(np.stack(strip), OUT / "one_person_five_fakes.gif", fps=3, width=960))

# %% [markdown]
# **What each method did to this person**
#
# * **Deepfakes**: an autoencoder trained on A's and B's faces decodes B's face in A's pose. A different man looks out of the same headdress; the face is softer than the original and the whole inner face lights up in the difference map.
# * **FaceSwap**: B's face is warped onto A's landmarks with a graphics pipeline. A visible colour step between the pasted face and A's skin, and the change reaches up into the forehead and headband.
# * **FaceShifter**: a GAN swap that also handles occlusions. Again a different identity, but colour-matched to A, with only faint edges in the difference map.
# * **Face2Face**: still A. His own face is re-rendered with B's expressions, so the difference map is bright only at the mouth and jaw (and a thin line at the headband, where the face model's edge meets the cloth).
# * **NeuralTextures**: also still A. The mouth and chin change; the rest of the face stays nearly dark. The bright strip on the collar is a change outside the face that we have not explained (HYPOTHESIS: the edge of the region the renderer paints).
#
# Look at the top row with the labels covered: the two re-enactments are hard to tell from the original even side by side, while the three swaps show another person.
#
# The difference maps are the whole story of section 2: a detector trained on swaps looks for a foreign face, and the bottom row shows that re-enactment leaves no foreign face to find.

# %% [markdown]
# **How to read it.** Bright = changed. Identity swaps replace the whole inner face, so they change a large area.
# Re-enactment keeps the person's own face and only moves it (expressions, mouth), so it changes much less.
# A detector that learned "look for a pasted face" has the most to find in the swaps and the least in re-enactment.

# %% [markdown]
# ## 2 · The DFDC winner on each FF++ method (c23)
#
# The 1st-place B7 from notebook 03, unchanged, 16 face crops per video, the winner's confident-strategy aggregation.
# The model never saw FF++, so every number here is a test.
# AUC per method = this method's fakes against the same 100 originals, with a 95% bootstrap CI over target videos.

# %%
model = D.load_winner()


def score_videos(df: pd.DataFrame, desc: str) -> pd.DataFrame:
    p, nf = [], []
    for r in tqdm(df.itertuples(), total=len(df), desc=desc):
        d = D.cached_faces(r.name, r.path, n_frames=N_FRAMES)
        fp = D.winner_predict(model, d["crops"])
        p.append(D.agg_confident(fp) if len(fp) else np.nan); nf.append(len(fp))
    return df.assign(p=p, faces=nf)


def per_method(df: pd.DataFrame) -> pd.DataFrame:
    real = df[df.method == "original"]
    rows = []
    for m in D.FFPP_METHODS:
        fk = df[df.method == m]
        if not len(fk):
            continue
        t = pd.concat([real, fk])
        a, lo, hi = ST.bootstrap_ci(ST.auc, t.label.to_numpy(), t.p.to_numpy(), t.group.to_numpy(), N_BOOT)
        rows.append({"method": m, "AUC": a, "lo": lo, "hi": hi, "fakes caught @ 0.5": float((fk.p > 0.5).mean()),
                     "median P(fake)": float(fk.p.median())})
    rows.append({"method": "original (real)", "AUC": np.nan, "lo": np.nan, "hi": np.nan,
                 "fakes caught @ 0.5": float((real.p > 0.5).mean()), "median P(fake)": float(real.p.median())})
    return pd.DataFrame(rows).set_index("method")


sc = {"c23": score_videos(ff["c23"], "FF++ c23")}
print(f"videos with no face found: {sc['c23'].p.isna().sum()} of {len(sc['c23'])}")
r23 = per_method(sc["c23"])
display(r23.round(3))
print("(for the original row, 'fakes caught' is the false-alarm rate: real videos called fake)")

# %%
fig, ax = plt.subplots(figsize=(8, 3.2))
t = r23.dropna(subset=["AUC"])
ax.barh(t.index, t.AUC, xerr=[t.AUC - t.lo, t.hi - t.AUC], color="#4a5568", capsize=3)
ax.axvline(0.5, ls=":", c="r"); ax.set_xlim(0.3, 1.0)
ax.set(xlabel="AUC vs 100 real FF++ videos (red = chance)", title="DFDC winner, unchanged, on FaceForensics++ c23")
plt.tight_layout(); plt.savefig(OUT / "auc_per_method.png", dpi=120); plt.show()

# %% [markdown]
# **Compare with section 1.** If the AUC falls with the changed area, the winner is a "find the pasted face" detector, which is what DFDC trained it to be (DFDC fakes are identity swaps).

# %% [markdown]
# ## 3 · Heavier compression: c23 to c40
#
# Same videos at c40 (H.264 with a much coarser quantiser). Compression erases exactly the fine texture that face-swap detectors rely on.
# FaceShifter has no c40 download here, so it has no c40 row.

# %%
sc["c40"] = score_videos(ff["c40"], "FF++ c40")
r40 = per_method(sc["c40"])
comp = pd.DataFrame({"AUC c23": r23.AUC, "AUC c40": r40.AUC, "false alarms c23": r23.loc["original (real)", "fakes caught @ 0.5"],
                     "false alarms c40": r40.loc["original (real)", "fakes caught @ 0.5"]}).dropna(subset=["AUC c40"])
comp["change"] = comp["AUC c40"] - comp["AUC c23"]
display(comp.round(3))

# %% [markdown]
# ## 4 · Celeb-DF v2
#
# The authors built Celeb-DF to fix FF++ Deepfakes' visible flaws: colour mismatch, flicker, low-resolution swapped faces.
# Real = Celeb-real + YouTube-real; fake = Celeb-synthesis. CI clusters = the identity shown, so a fake and the real videos of the same person move together.

# %%
sc_celeb = score_videos(celeb, "Celeb-DF test")
a, lo, hi = ST.bootstrap_ci(ST.auc, sc_celeb.label.to_numpy(), sc_celeb.p.to_numpy(), sc_celeb.group.to_numpy(), N_BOOT)
celeb_tab = pd.DataFrame([{"set": "Celeb-DF v2 test", "videos": len(sc_celeb), "AUC": a, "lo": lo, "hi": hi,
                           "fakes caught @ 0.5": float((sc_celeb[sc_celeb.label == 1].p > 0.5).mean()),
                           "real called fake @ 0.5": float((sc_celeb[sc_celeb.label == 0].p > 0.5).mean())}])
display(celeb_tab.round(3))
fig, ax = plt.subplots(figsize=(7, 2.8))
for lab, name in [(0, "real"), (1, "fake")]:
    ax.hist(sc_celeb[sc_celeb.label == lab].p, bins=25, range=(0, 1), alpha=0.6, label=name)
ax.set(xlabel="video P(fake)", ylabel="videos", title="DFDC winner on Celeb-DF v2"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5 · The hidden benchmark: one honest submission
#
# The FF++ benchmark gives 1,000 single frames (PNG) from unknown videos at unknown compression, and keeps the labels.
# Its rules: choose every setting on training data, submit once, and wait two weeks before any change.
#
# The only setting we choose is the **threshold** that turns P(fake) into "fake" or "real", on our FF++ videos (c23 and c40, the four benchmark methods plus originals).
# Two reasonable-sounding rules, compared:
#
# * **mean of per-class accuracies**: each of the five classes (four methods + pristine) counts one fifth. Real frames are then one vote against four.
# * **balanced real/fake accuracy**: real counts one half, all fakes together one half. This is the question "is this frame fake?" without assuming how many of each method the test holds.
#
# A frame has one face crop, so the frame score is that crop's P(fake); a frame with no face found gets "real".

# %%
train = pd.concat([sc["c23"], sc["c40"]])
train = train[train.method != "FaceShifter"].dropna(subset=["p"])
grid = np.unique(np.quantile(train.p, np.linspace(0.01, 0.99, 197)))   # thresholds where the scores are


def per_class_acc(th):
    return np.mean([((g.p > th) == g.label).mean() for _, g in train.groupby("method")])


def balanced_acc(th):
    return np.mean([((g.p > th) == g.label).mean() for _, g in train.groupby("label")])


rules = {"mean of per-class accuracies": np.array([per_class_acc(t) for t in grid]),
         "balanced real/fake accuracy": np.array([balanced_acc(t) for t in grid])}
ths = {k: float(grid[v.argmax()]) for k, v in rules.items()}
display(pd.DataFrame([{"rule": k, "threshold": ths[k], "value at its threshold": v.max(),
                       "real videos called real": float((train[train.label == 0].p <= ths[k]).mean()),
                       "fake videos called fake": float((train[train.label == 1].p > ths[k]).mean())}
                      for k, v in rules.items()]).round(4))
TH = ths["balanced real/fake accuracy"]
fig, ax = plt.subplots(figsize=(7, 2.6))
for k, v in rules.items():
    ax.plot(grid, v, label=k); ax.axvline(ths[k], ls=":", c=ax.lines[-1].get_color())
ax.set(xscale="log", xlabel="threshold (log scale)", ylabel="accuracy"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **The rule picks the threshold.** With four fake classes and one real, the per-class rule gains more by catching re-enactments (worth two votes) than it loses on real videos (one vote), so it can push the threshold down until most real videos are called fake.
# We use the balanced rule: the benchmark does not tell us its class mix, and a detector that calls almost everything fake is useless to anyone checking a single frame.

# %%
bp = []
for p in tqdm(bench, desc="benchmark frames"):
    from PIL import Image
    img = np.asarray(Image.open(p).convert("RGB"))
    faces = D.detect(img)
    if not len(faces):
        bp.append(np.nan); continue
    c, _ = D.crop(img, faces[0], 380)
    bp.append(float(D.winner_predict(model, c[None])[0]))
bench_df = pd.DataFrame({"file": [p.name for p in bench], "p": bp})
bench_df["label"] = np.where(bench_df.p > TH, "fake", "real")
print(f"no face found: {bench_df.p.isna().sum()} of {len(bench_df)}; called fake: {(bench_df.label == 'fake').mean():.0%}")
sub = OUT / "ffpp_benchmark_submission.json"
sub.write_text(json.dumps(dict(zip(bench_df.file, bench_df.label)), indent=0))
with zipfile.ZipFile(OUT / "ffpp_benchmark_submission.zip", "w") as z:
    z.write(sub, sub.name)
print("submission file written (NOT submitted):", (OUT / "ffpp_benchmark_submission.zip").relative_to(C.ROOT))
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.hist(bench_df.p.dropna(), bins=25, range=(0, 1), color="#4a5568"); ax.axvline(TH, ls=":", c="r")
ax.set(xlabel="frame P(fake)", ylabel="frames", title="hidden benchmark: score distribution (labels unknown)"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Why one submission.** If we tried five thresholds on the server and kept the best, the leaderboard number would partly measure our luck with the hidden labels, the DFDC public-leaderboard trap from notebook 01.
# Whether to submit is a human decision: the result goes public under a name.
#
# Note the mismatch: our threshold comes from **video** scores (16 crops, confident aggregation), the benchmark scores **single frames**. Single frames are noisier, so expect the benchmark accuracy to sit below the video accuracy.

# %% [markdown]
# ## 6 · What this says
#
# Computed from the tables above.

# %%
print("FF++ c23, DFDC winner unchanged (AUC vs 100 originals):")
for m, r in r23.dropna(subset=["AUC"]).iterrows():
    print(f"  {m:15s} {r.AUC:.3f} [{r.lo:.2f}, {r.hi:.2f}]   changed area {where.loc[m, 'changed area']:.1%}")
print(f"  real FF++ videos called fake at 0.5: {r23.loc['original (real)', 'fakes caught @ 0.5']:.0%}")
print("c23 -> c40 AUC change:", ", ".join(f"{m} {v:+.3f}" for m, v in comp.change.items()))
print(f"Celeb-DF v2 test: AUC {celeb_tab.AUC[0]:.3f} [{celeb_tab.lo[0]:.2f}, {celeb_tab.hi[0]:.2f}]")
ca = where.loc[r23.dropna(subset=['AUC']).index, "changed area"]
print(f"rank correlation, changed area vs AUC across methods: {pd.Series(r23.dropna(subset=['AUC']).AUC).corr(ca, method='spearman'):.2f} (5 points)")

# %% [markdown]
# ## Lessons
#
# 1. **One dataset, five generators.** FF++ is the cheapest way to see that "a deepfake detector" is really a detector of the methods it trained on.
# 2. **Know what each method changes.** Identity swaps replace the inner face; re-enactment only moves the person's own face. The averaged difference map, computed in seconds, predicts which methods a swap detector will miss.
# 3. **Compression is an attack you get for free.** Every platform recompresses. Report scores at the compression the detector will meet, and the false-alarm rate with it: c40 changes both.
# 4. **"Harder" depends on the detector.** Celeb-DF was built to be harder than FF++ *for detectors trained on FF++*. A detector trained on DFDC's identity swaps meets Celeb-DF's identity swaps as familiar ground; compare its Celeb-DF score with its FF++ re-enactment scores above.
# 5. **A hidden test is only honest once.** Choose settings on training data, write one file, submit once.
#
# ## Caveats
#
# * 100 target videos per method (of 1,000), 16 frames per video; CIs cover sampling within these.
# * One of the winner's seven seeds. Faces from YuNet with a 30% margin, not the winner's MTCNN.
# * The mouth box is a fixed margin around two landmarks; "mouth share" is a rough location measure.
# * Five methods are five points: the correlation in section 6 is a description, not a test.
