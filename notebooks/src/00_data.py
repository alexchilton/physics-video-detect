# %% [markdown]
# # 00 · Data: a small, matched set of real and generated fluid clips
#
# **The problem.**
# We want to know whether physical-plausibility signals can tell real video from AI-generated video.
# The focus is smoke and liquids, where physics is hard to fake.
# A fair test needs real and fake clips that differ in *how they were made*, not in *what they show* or *how they were encoded*.
#
# **What this notebook builds.**
# One manifest CSV that lists every clip with its label, source, generator, scene and native format.
# Every clip, real or fake, is re-encoded the same way, so the last compression step cannot be the signal.
#
# **The data.**
#
# | source | label | what | why it is here |
# |---|---|---|---|
# | Physics-IQ (DeepMind) | real | lab videos of fluids, flames, solids; 3 cameras, 2 takes | real physics, and take 1 vs take 2 is our real-vs-real noise floor |
# | GenVidBench (Pair1/Pair2) | fake | ModelScope T2V, CogVideo, SVD clips whose captions mention smoke, fire, water, balls... | generator variety with per-clip captions |
# | `data/generated_matched/` | fake | your own image-to-video continuations of Physics-IQ switch frames | the *clean* test: same scene, same first frame |
#
# **Run order:** `00` → `01` → `02` → `03` (→ `04`). Set `PVD_QUICK=0` for the full run.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"     # QUICK: small subsets everywhere, minutes not hours
DOWNLOAD = False                                       # True: (re)run the downloaders from this notebook

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Video, display

from pvd import config as C, data, download, synthetic as S, viz
C.seed_everything()
pd.set_option("display.max_colwidth", 70)
print("QUICK =", QUICK, "| root:", C.ROOT)

# %% [markdown]
# ## 1 · The pipeline at a glance

# %%
viz.pipeline_diagram([("download", "Physics-IQ + GenVidBench"), ("filter", "caption keywords\nper-category quota"),
                      ("normalise", "integer fps decimation\n512 px, ≤5 s, x264 CRF 23"),
                      ("manifest.csv", "label, source, generator,\nscene, native format"),
                      ("notebooks 01-04", "features, surprise,\nclassifiers")],
                     title="From downloads to one manifest")
plt.show()

# %% [markdown]
# ## 2 · Download (skipped if the files are already there)
#
# Physics-IQ comes from its public Google Cloud bucket over plain HTTPS.
# GenVidBench comes from Hugging Face (`jian-0/GenVidBench`); its archives are 2.7–4.5 GB each.
# If a download fails, the code stops with a `MANUAL ACTION NEEDED` message; it never substitutes other data.

# %%
if DOWNLOAD:
    download.download_physics_iq()
    download.download_genvidbench()
for p in [C.RAW / "physics_iq", C.RAW / "genvidbench" / "selection.json"]:
    print(("OK      " if p.exists() else "MISSING ") + str(p.relative_to(C.ROOT)))

# %% [markdown]
# ### How the fakes were chosen
#
# Captions are matched against three keyword lists, one per category.
# Matching is on whole words, and non-fluid compounds such as "fire hydrant" or "fireworks" are removed first.
# Each generator contributes at most `QUOTA` clips per category.

# %%
print("gas:      ", C.GAS_KEYWORDS)
print("liquid:   ", C.LIQUID_KEYWORDS)
print("non_fluid:", C.NON_FLUID_KEYWORDS)
print("quota per generator:", C.QUOTA)
for cap in ["a fire hydrant on a street", "smoke billowing over a town", "pouring water into a glass",
            "fireworks over the city", "a ball rolling down a ramp"]:
    kws = download.keywords_in(cap)
    print(f"{cap!r:35} -> {kws} -> {download.category_of(kws) if kws else 'not kept'}")

# %% [markdown]
# ## 3 · Normalisation: same container for every clip
#
# Every clip is decoded and re-encoded with one recipe: short side 512 px, at most 5 s, H.264 at CRF 23, no audio.
#
# **Frame rate is the subtle part.**
# Duplicating frames to raise the fps makes every second flow field zero, which looks exactly like a periodic flicker.
# Dropping frames unevenly (24 → 16 keeps 2 of every 3) adds a judder at half the frame rate.
# So the code only *decimates by an integer*: 30 → 15, 24 → 12, 16 → 16, 8 → 8.
# The small example below shows what an uneven drop does to a perfectly smooth motion.

# %%
t24 = np.arange(48) / 24                       # a dot moving at constant speed, filmed at 24 fps
x = 100 * t24
uneven = x[np.r_[[i for i in range(48) if i % 3 != 2]]]     # 24 -> 16 by dropping every third frame
even = x[::2]                                   # 24 -> 12 by integer decimation
fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
ax[0].plot(np.diff(uneven), "o-", color=viz.FAKE_C); ax[0].set_title("24→16 fps (uneven): displacement per frame")
ax[1].plot(np.diff(even), "o-", color=viz.REAL_C); ax[1].set_title("24→12 fps (integer): displacement per frame")
for a in ax: a.set_xlabel("frame"); a.set_ylabel("px")
plt.tight_layout(); plt.show()
print("decimated_fps examples:", {f: data.decimated_fps(f) for f in [8, 10, 16, 24, 25, 30, 60]})

# %% [markdown]
# ## 4 · Build the manifest

# %%
if not C.MANIFEST.exists():
    data.build_manifest()
df = pd.read_csv(C.MANIFEST)
print(len(df), "clips")
df.head(3).T

# %% [markdown]
# ### Column reference
#
# | column | meaning |
# |---|---|
# | `label` | real / fake |
# | `source` | physics_iq, genvidbench, self_generated |
# | `generator` | real, modelscope_t2v, cogvideo, svd, or the folder name of your own fakes |
# | `category` | gas (smoke, flame), liquid, non_fluid (solids, optics, magnetism) |
# | `scenario`, `scenario_id`, `take_num`, `perspective` | Physics-IQ scene; take 1 and take 2 share `pair_id` |
# | `group` | the unit for grouped CV and the cluster bootstrap (scene for real, generator for web fakes) |
# | `native_*`, `fps`, `n_frames`, `upscale` | format before and after normalisation |

# %%
comp = df.groupby(["generator", "category"]).size().unstack(fill_value=0)
display(comp)
fig, ax = plt.subplots(figsize=(7, 3))
comp.plot.barh(stacked=True, ax=ax, color=["#e53e3e", "#3182ce", "#718096"])
ax.set_xlabel("clips"); ax.set_title("Clips per generator and category"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5 · The confound you must keep in mind
#
# The real clips were filmed in 4K at 16 fps for 5 s.
# The web fakes are 256–1280 px, 8–10 fps and 1.4–4 s long.
# Any detector, physics-based or not, could separate them on format alone.
# Notebooks 01–03 therefore (a) compare every clip in one **common view** (8 fps, first 14 frames, 256 px), and
# (b) put **nuisance features** (sharpness, resolution, brightness) in the same results table as the physics features.

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3))
for g, d in df.groupby("generator"):
    c = viz.REAL_C if g == "real" else None
    ax[0].scatter(d.native_w, d.native_h, label=g, s=18, color=c)
    ax[1].hist(d.native_fps, bins=np.arange(5, 32, 1), alpha=0.6, label=g, color=c)
    ax[2].hist(d.native_duration, bins=np.linspace(0, 6, 25), alpha=0.6, label=g, color=c)
ax[0].set(xscale="log", yscale="log", xlabel="native width", ylabel="native height", title="resolution")
ax[1].set(xlabel="native fps", title="frame rate"); ax[2].set(xlabel="seconds", title="duration")
ax[0].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6 · Look at the data
#
# Five frames from one clip per generator and category.

# %%
def strip(row, n=5, title=None):
    fr = data.load_video(C.ROOT / row.path)
    fig, ax = plt.subplots(figsize=(13, 2.4))
    viz.frame_strip(fr, n, ax, title or f"{row.generator} · {row.category} · {str(row.caption)[:80]}")
    plt.show()

for (g, cat), d in df.groupby(["generator", "category"]):
    strip(d.sample(1, random_state=0).iloc[0])

# %% [markdown]
# ## 7 · The real-vs-real noise floor: take 1 vs take 2
#
# Physics-IQ filmed each scene twice under the same conditions.
# Any feature difference between two takes of the same scene is natural variability, not fakeness.
# A feature is only useful if real-vs-fake differences are clearly larger than take-to-take differences.

# %%
pair = df[(df.scenario == "paper-smoke") & (df.perspective == "center")].sort_values("take_num")
for _, r in pair.iterrows():
    strip(r, title=f"paper-smoke · center · take {int(r.take_num)}")

# %% [markdown]
# ## 8 · Hook: your own image-to-video fakes (`data/generated_matched/`)
#
# This is the cleanest experiment, because real and fake share the scene and the first frame.
#
# 1. Take a Physics-IQ **switch frame** (below; files in `data/raw/physics_iq/switch-frames/`).
# 2. Generate a ~5 s continuation with Veo, Kling, Runway, Wan, etc.
# 3. Save it as `data/generated_matched/<generator>/<4-digit id>_anything.mp4`, e.g. `data/generated_matched/veo3/0139_smoke.mp4`.
# 4. Rerun `data.build_manifest()`. The clip is paired with the real take-1 clip of that id (same `pair_id`, same `group`).

# %%
sw = sorted((C.RAW / "physics_iq" / "switch-frames").glob("*.jpg"))
fluid_sw = [p for p in sw if download.parse_piq_name(p.name)["scenario"] in C.FLUID_SCENARIOS
            and "center" in p.name]
fig, axs = plt.subplots(2, 4, figsize=(14, 4.4))
import imageio.v3 as iio
for a, p in zip(axs.ravel(), fluid_sw[:8]):
    a.imshow(iio.imread(p)); a.set_title(p.name[:4] + " " + download.parse_piq_name(p.name)["scenario"], fontsize=8); a.axis("off")
plt.suptitle("Conditioning frames for matched fakes (centre camera)"); plt.tight_layout(); plt.show()
print(len(fluid_sw), "fluid switch frames (centre camera); all perspectives:",
      sum(download.parse_piq_name(p.name)["scenario"] in C.FLUID_SCENARIOS for p in sw))

# %%
# Dry run of the pairing logic, no files needed:
piq_rows = df[df.source == "physics_iq"].to_dict("records")
for name in ["0139_veo.mp4", "paper-smoke_center_kling.mp4", "random_name.mp4"]:
    m = data.match_generated(C.GENERATED_MATCHED / "veo3" / name, piq_rows)
    print(f"{name:32} -> {None if m is None else (m['scenario_id'], m['scenario'], m['perspective'])}")
print("files currently in generated_matched:", len(list(C.GENERATED_MATCHED.rglob('*.mp4'))))

# %% [markdown]
# ## 9 · Single-video mode: "the suspicious clip"
#
# `data.ingest_single(path)` normalises any MP4 exactly like the dataset and returns a manifest-style row.
# It is *not* added to the manifest, so it can never leak into the reference distributions.
# As a stand-in, we render a toy smoke plume whose texture "swims" (re-synthesises instead of moving) and ingest it.
# Point `SUSPICIOUS` at your own clip to use it in every later notebook.

# %%
SUSPICIOUS = os.environ.get("PVD_SUSPICIOUS", str(C.OUTPUTS / "toy_suspicious_swim.mp4"))
if SUSPICIOUS.endswith("toy_suspicious_swim.mp4") and not os.path.exists(SUSPICIOUS):
    fr, _ = S.toy_smoke(80, 256, "swim", seed=3)
    viz.write_video(fr, SUSPICIOUS, fps=16)
row = data.ingest_single(SUSPICIOUS)
print({k: row[k] for k in ["clip_id", "path", "native_w", "native_h", "native_fps", "fps", "n_frames"]})
display(Video(str(C.ROOT / row["path"]), width=320, embed=True))
_ = (C.OUTPUTS / "suspicious.json").write_text(json.dumps({"source": SUSPICIOUS, "row": row}, default=str))

# %% [markdown]
# ## 10 · QUICK subset used by the later notebooks

# %%
q = data.load_manifest(quick=True, n_quick=10)
display(q[["generator", "category", "scenario", "take_num", "caption"]])

# %% [markdown]
# ## Summary
#
# * The manifest lists every clip with its native format, so format confounds stay visible.
# * The web fakes differ from the real clips in resolution, fps and length; later notebooks control for this with a common view and nuisance baselines.
# * Physics-IQ take 1 vs take 2 gives the real-vs-real noise floor.
# * Your own image-to-video fakes drop into `data/generated_matched/` and pair automatically by scene id.
