# %% [markdown]
# # 00 · Data: real and AI-generated scenes, matched by topic
#
# **The problem.**
# Face deepfake detectors look at faces.
# Most generated video has no face in it: a car crash, a dog running, a glass being filled, smoke rising.
# We ask whether such clips betray themselves through **physics and motion errors**:
# objects that float, teleport, pass through each other or change shape, and textures that "swim" instead of moving.
#
# **What this notebook builds.**
# One manifest CSV that lists every clip with its label, source, generator, topic and native format.
# Every clip, real or fake, is re-encoded the same way, so the last compression step cannot be the signal.
#
# **The data.**
#
# | source | label | what | why it is here |
# |---|---|---|---|
# | Vript (via GenVidBench) | real | web video scenes with captions and semantic labels; we stream a 10 GB prefix | real everyday scenes, **matched by topic** to the fakes |
# | GenVidBench Pair1/Pair2 | fake | ModelScope T2V, CogVideo, SVD clips with captions and semantic labels | three generators of different type (text-to-video, text-to-video, image-to-video) |
# | Physics-IQ (DeepMind) | real | lab videos: collisions, falling objects, liquids, flames; 3 cameras, 2 takes | controlled physics, and take 1 vs take 2 is the real-vs-real noise floor |
# | `data/generated_matched/` | fake | your own image-to-video continuations of Physics-IQ start frames | the *clean* test: same scene, same first frame |
#
# **Topics.** Every clip gets one topic from its caption and semantic label:
# `crash` (crashes, collisions, explosions), `gas` (smoke, fire, fog), `liquid` (water, waves, pouring),
# `falling_rigid` (falling, bouncing, thrown objects), `people`, `animals`, `vehicles`, `other`.
#
# **Run order:** `00` → `01` → `02` → `03` (→ `04`). Set `PVD_QUICK=0` for the full run.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"     # QUICK: small subsets everywhere, minutes not hours
DOWNLOAD = False                                       # True: (re)run the downloaders from this notebook

import json
import imageio.v3 as iio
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
viz.pipeline_diagram([("download", "Vript prefix, GenVidBench,\nPhysics-IQ"), ("label topics", "caption regex +\nsemantic object label"),
                      ("quota", "same topics for\nreal and fake"),
                      ("normalise", "integer fps decimation\n512 px, ≤5 s, x264 CRF 23"),
                      ("manifest.csv", "label, source, generator,\ntopic, native format"),
                      ("notebooks 01-04", "flow physics, surprise,\nclassifiers, XAI")],
                     title="From downloads to one manifest")
plt.show()

# %% [markdown]
# ### The whole system
#
# Three independent ways to score a clip: hand-built flow physics (01), a world model's surprise (02) and learned detectors (04).
# All are judged on the same folds against a nuisance baseline (03).

# %%
from IPython.display import Image
display(Image(filename=str(C.ROOT / "docs/diagrams/system_overview.png")))

# %% [markdown]
# ## 2 · Download (skipped if the files are already there)
#
# * Physics-IQ: public Google Cloud bucket over plain HTTPS.
# * GenVidBench fakes: Hugging Face `jian-0/GenVidBench`; archives of 2.7–4.5 GB.
# * Vript real clips: the 49 GB archive is **streamed**, and only its first 10 GB is kept. RAR stores each file's header inline, so a prefix of the archive is a valid archive of its first files. The files are ordered by YouTube id, which is unrelated to content, so the prefix is a random sample.
#
# If a download fails, the code stops with `MANUAL ACTION NEEDED`; it never substitutes other data.

# %%
if DOWNLOAD:
    download.download_physics_iq()
    download.download_genvidbench()
    download.stream_vript(C.VRIPT_GB); download.select_vript()
for p in [C.RAW / "physics_iq", C.RAW / "genvidbench" / "selection.json", C.RAW / "vript" / "selection.json"]:
    print(("OK      " if p.exists() else "MISSING ") + str(p.relative_to(C.ROOT)))

# %% [markdown]
# ### How topics are assigned
#
# The first topic in this order whose word list matches the caption wins; the semantic object label (Vehicles, People, Animals) is a fallback.
# Compounds like "fire hydrant" or "fireworks" are removed first.

# %%
for t, d in C.TOPICS.items():
    print(f"{t:14s} label={d.get('label', '-'):9s} rx={d['rx']}")
print()
for cap, obj in [("a car crashes into a wall", None), ("a fire hydrant on a street", "Buildings"),
                 ("smoke billowing over a town", None), ("a dog running in a park", "Animals"),
                 ("a truck driving down a dirt road", "Vehicles"), ("a ball bouncing down the stairs", None),
                 ("a woman cooking", "People"), ("a bowl of soup", "Food")]:
    print(f"{cap!r:36} label={obj!s:9} -> {download.topic_of(cap, obj)}")

# %% [markdown]
# ## 3 · Normalisation: the same container for every clip
#
# Every clip is decoded and re-encoded with one recipe: short side 512 px, at most 5 s, H.264 at CRF 23, no audio.
#
# **Frame rate is the subtle part.**
# Duplicating frames to raise the fps makes every second flow field zero, which looks like a periodic flicker.
# Dropping frames unevenly (24 → 16 keeps 2 of every 3) adds a judder at half the frame rate.
# So the code only *decimates by an integer*: 30 → 15, 24 → 12, 16 → 16, 8 → 8.
# The example below shows an uneven drop on a perfectly smooth motion.

# %%
t24 = np.arange(48) / 24
x = 100 * t24
uneven = x[np.r_[[i for i in range(48) if i % 3 != 2]]]
even = x[::2]
fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
ax[0].plot(np.diff(uneven), "o-", color=viz.FAKE_C); ax[0].set_title("24→16 fps (uneven): displacement per frame")
ax[1].plot(np.diff(even), "o-", color=viz.REAL_C); ax[1].set_title("24→12 fps (integer): displacement per frame")
for a in ax: a.set_xlabel("frame"); a.set_ylabel("px")
plt.tight_layout(); plt.show()
print("decimated_fps examples:", {f: data.decimated_fps(f) for f in [8, 10, 16, 24, 25, 30, 60]})

# %% [markdown]
# ## 4 · The manifest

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
# | `source` | vript (real web), physics_iq (real lab), genvidbench (fake web), self_generated (your fakes) |
# | `generator` | real_web, real, modelscope_t2v, cogvideo, svd, or the folder name of your own fakes |
# | `topic` | crash, gas, liquid, falling_rigid, people, animals, vehicles, other |
# | `scenario`, `scenario_id`, `take_num`, `perspective` | Physics-IQ scene; take 1 and take 2 share `pair_id` |
# | `group` | unit for grouped CV and the cluster bootstrap: YouTube video (Vript), scene (Physics-IQ), generator (fakes) |
# | `native_*`, `fps`, `n_frames`, `upscale` | format before and after normalisation |

# %%
comp = df.groupby(["generator", "topic"]).size().unstack(fill_value=0)[[t for t in C.TOPIC_ORDER if t in set(df.topic)]]
display(comp)
fig, ax = plt.subplots(figsize=(9, 3.4))
comp.T.plot.bar(ax=ax, width=0.8)
ax.set_ylabel("clips"); ax.set_title("Clips per topic and generator"); plt.xticks(rotation=0); plt.tight_layout(); plt.show()

# %% [markdown]
# ### A dataset problem we found: duplicated takes in Physics-IQ
#
# In the public Physics-IQ bucket, 40 of 198 "take 2" files are byte-identical copies of take 1 (checked with the bucket's md5 metadata).
# A copy would fake a zero take-to-take noise floor, so the manifest builder drops every take-2 file whose bytes equal its take 1.

# %%
piq = df[df.source == "physics_iq"]
print("Physics-IQ clips kept:", len(piq), "| scenes with both takes:",
      int((piq.groupby(["pair_id", "perspective"]).size() == 2).sum()))

# %% [markdown]
# ## 5 · Format: the confound to keep in mind
#
# Real web clips, lab clips and fakes differ in resolution, frame rate and length.
# A detector could separate them on format alone, without any physics.
# So notebooks 01–03 compare clips in one **common view** (about 8 fps, first 14 frames, 256 px) and put
# **nuisance features** (sharpness, resolution, brightness) in the same results tables as the physics features.

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
for g, d in df.groupby("generator"):
    ax[0].scatter(d.native_w, d.native_h, label=g, s=14, alpha=0.7)
    ax[1].hist(d.native_fps, bins=np.arange(5, 32, 1), alpha=0.55, label=g)
    ax[2].hist(d.native_duration.clip(upper=12), bins=np.linspace(0, 12, 25), alpha=0.55, label=g)
ax[0].set(xscale="log", yscale="log", xlabel="native width", ylabel="native height", title="resolution")
ax[1].set(xlabel="native fps", title="frame rate"); ax[2].set(xlabel="seconds (clipped at 12)", title="duration")
ax[0].legend(fontsize=7); plt.tight_layout(); plt.show()
display(df.groupby("generator")[["native_w", "native_h", "native_fps", "native_duration"]].median())

# %% [markdown]
# ## 6 · Look at the data: one real and one generated clip per topic

# %%
# UCF-Crime CCTV clips (real accidents, explosions, arson) show real people being hurt.
# They are used as data points only and are never displayed in this repo.
def strip(row, ax, n=5):
    fr = data.load_video(C.ROOT / row.path)
    viz.frame_strip(fr, n, ax, f"{row.label} · {row.generator} · {str(row.caption)[:90]}")

for t in [t for t in C.TOPIC_ORDER if t in set(df.topic)]:
    real = df[(df.topic == t) & df.source.isin(["vript", "nexar"])]
    fake = df[(df.topic == t) & (df.label == "fake")]
    if not len(real) or not len(fake):
        continue
    fig, ax = plt.subplots(2, 1, figsize=(13, 4.6))
    strip(real.sample(1, random_state=0).iloc[0], ax[0]); strip(fake.sample(1, random_state=0).iloc[0], ax[1])
    fig.suptitle(f"topic: {t}", x=0.01, ha="left", weight="bold"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6b · Watch them: real and generated, playing side by side
#
# Stills hide most generation errors; motion shows them.
# Each row plays one **real** clip (left) and one clip from **each generator** with the same topic.
# Look for objects that drift, melt or pop in and out, motion that is too smooth or too slow,
# and textures that boil in place.
# For `crash`, the real clip is a dashcam collision from the Nexar dataset.
# (GIFs: 8 fps, at most 3 s, 200 px high. The full clips are in `data/clips/`.)

# %%
MEDIA = C.OUTPUTS / "00"
gal_topics = [t for t in C.TOPIC_ORDER if t != "other" and t in set(df.topic)]
for t in gal_topics:
    real_pool = df[(df.topic == t) & df.source.isin(["vript", "nexar"])]
    if not len(real_pool):
        real_pool = df[(df.topic == t) & (df.label == "real")]
    picks = [real_pool.sample(1, random_state=1).iloc[0]] if len(real_pool) else []
    for g in sorted(df[df.label == "fake"].generator.unique()):
        d = df[(df.topic == t) & (df.generator == g)]
        if len(d):
            picks.append(d.sample(1, random_state=1).iloc[0])
    if len(picks) < 2:
        continue
    clips = [data.common_view(data.load_video(C.ROOT / r.path), r.fps, 8)[:24] for r in picks]
    tile = viz.side_by_side(clips, [f"{'REAL' if r.label == 'real' else 'FAKE'} {r.generator}" for r in picks])
    print(f"{t}:  " + "  |  ".join(f"{r.generator}: {str(r.caption)[:45]}" for r in picks))
    display(viz.gif(tile, MEDIA / f"gallery_{t}.gif", fps=8, width=1100, max_frames=24))

# %% [markdown]
# ## 7 · The real-vs-real noise floor: take 1 vs take 2
#
# Physics-IQ filmed each scene twice under the same conditions.
# Any feature difference between two takes is natural variability, not fakeness.
# A feature is only useful if real-vs-fake differences are clearly larger than take-to-take differences.

# %%
both = piq.groupby(["pair_id", "perspective"]).filter(lambda d: len(d) == 2)
pair = both[both.topic == "falling_rigid"].sort_values(["pair_id", "take_num"]).head(2)
fig, ax = plt.subplots(2, 1, figsize=(13, 4.6))
for a, (_, r) in zip(ax, pair.iterrows()):
    viz.frame_strip(data.load_video(C.ROOT / r.path), 5, a, f"{r.scenario} · {r.perspective} · take {int(r.take_num)}")
plt.tight_layout(); plt.show()
clips = [data.load_video(C.ROOT / r.path)[::2][:32] for _, r in pair.iterrows()]
display(viz.gif(viz.side_by_side(clips, [f"take {int(r.take_num)}" for _, r in pair.iterrows()]), MEDIA / "takes.gif", fps=8, width=700, max_frames=32))

# %% [markdown]
# ## 8 · Hook: your own image-to-video fakes (`data/generated_matched/`)
#
# The cleanest experiment: real and fake share the scene and the first frame.
#
# 1. Take a Physics-IQ **switch frame** (examples below; all in `data/raw/physics_iq/switch-frames/`).
# 2. Generate a ~5 s continuation with Veo, Kling, Runway, Wan, etc.
# 3. Save it as `data/generated_matched/<generator>/<4-digit id>_anything.mp4`, e.g. `data/generated_matched/veo3/0139_smoke.mp4`.
# 4. Rerun `data.build_manifest()`. The clip is paired with the real take-1 clip of that id (same `pair_id`, same `group`).

# %%
sw = sorted((C.RAW / "physics_iq" / "switch-frames").glob("*.jpg"))
pick = {}
for p in sw:
    info = download.parse_piq_name(p.name)
    t = data.piq_topic(info["scenario"])
    if info["perspective"] == "center" and len(pick.get(t, [])) < 2:
        pick.setdefault(t, []).append(p)
shown = [p for ps in pick.values() for p in ps][:8]
fig, axs = plt.subplots(2, 4, figsize=(14, 4.4))
for a, p in zip(axs.ravel(), shown):
    info = download.parse_piq_name(p.name)
    a.imshow(iio.imread(p)); a.set_title(f"{p.name[:4]} {info['scenario']} ({data.piq_topic(info['scenario'])})", fontsize=8); a.axis("off")
plt.suptitle("Conditioning frames for matched fakes (centre camera)"); plt.tight_layout(); plt.show()
print(len(sw), "switch frames in total (3 cameras x 198 scenes)")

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
# As a stand-in we render a toy ball that **passes through the floor** (no collision) and ingest it.
# Set `PVD_SUSPICIOUS=/path/to/clip.mp4` to use your own clip in every later notebook.

# %%
SUSPICIOUS = os.environ.get("PVD_SUSPICIOUS", str(C.OUTPUTS / "toy_suspicious_passthrough.mp4"))
if SUSPICIOUS.endswith("toy_suspicious_passthrough.mp4") and not os.path.exists(SUSPICIOUS):
    fr, _ = S.toy_ball(80, 256, "passthrough", seed=3)
    viz.write_video(fr, SUSPICIOUS, fps=16)
row = data.ingest_single(SUSPICIOUS)
print({k: row[k] for k in ["clip_id", "path", "native_w", "native_h", "native_fps", "fps", "n_frames"]})
display(viz.gif_from_video(C.ROOT / row["path"], C.OUTPUTS / "00" / "suspicious.gif", width=256))
_ = (C.OUTPUTS / "suspicious.json").write_text(json.dumps({"source": SUSPICIOUS, "row": row}, default=str))

# %% [markdown]
# ## 10 · The QUICK subset used by the later notebooks

# %%
q = data.load_manifest(quick=True, n_quick=12)
display(q[["label", "source", "generator", "topic", "caption"]])

# %% [markdown]
# ## Summary
#
# * Real web clips and fakes are matched by **topic** (crash, gas, liquid, falling_rigid, people, animals, vehicles, other), not by exact content.
# * Physics-IQ adds controlled lab physics, the take-1/take-2 noise floor, and the start frames for your own matched fakes.
# * Formats differ between sources; later notebooks control for this with a common view and nuisance baselines.
# * Real crashes are rare in web video, so the `crash` topic has fewer real clips than fakes.
