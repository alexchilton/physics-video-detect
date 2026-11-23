# %% [markdown]
# # Wild 01 · A haggis from Facebook: one real-world reel through the detector
#
# **The situation.** A friend sends a 25-second Facebook reel, "Tracking The White Tash Haggis": hikers in snow follow small tracks to a furry creature with a white moustache that pops out of a snow hole, takes a miniature of whisky and pulls back in.
# Is it real? (A note from the friend, an Edinburgh graduate who has walked the Glencoe way: the haggis is real. The question is only whether *this video* of one is.)
#
# **What this notebook does.**
# 1. Looks at the reel.
# 2. Cuts it into five 5-second windows and scores each with the main project's best detector: a linear probe on V-JEPA 2 features (notebooks 04-06), ranked against real clips.
# 3. Looks closely at what the detector cannot see: the text on the bottle.
#
# | section | question |
# |---|---|
# | 0 | The file: where it came from, its format |
# | 1 | Frames every two seconds |
# | 2 | The detector, window by window |
# | 3 | The bottle label, frame by frame |
# | 4 | Lessons |
#
# **Data rules.** The reel is a public Facebook post, downloaded with `yt-dlp` for this analysis only; it is a small file kept in git under `data/wild/`, and only small frames are shown. No face is visible in it: the hikers appear as boots and gloves.

# %%
import json
import subprocess
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import config as C, data, embed as E
OUT = C.OUTPUTS / "wild01"; OUT.mkdir(parents=True, exist_ok=True)
SRC = C.ROOT / "data/wild/fb_reel_2070678676963470/reel.mp4"

# %% [markdown]
# ## 0 · The file
#
# | field | meaning |
# |---|---|
# | uploader, title | from the post (yt-dlp's info file) |
# | codec, size, fps | of the file Facebook serves: re-encoded by Facebook, so any trace of the original encoder is gone |

# %%
info = json.loads((SRC.parent / "reel.info.json").read_text())
pr = data.probe(SRC)
display(pd.DataFrame([{"uploader": info.get("uploader"), "title": info.get("description", "").split("\n")[0], "upload date": info.get("upload_date"),
                       "duration (s)": pr["duration"], "size": f"{pr['w']} x {pr['h']}", "fps": pr["fps"],
                       "codec": subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(SRC)],
                                               capture_output=True, text=True).stdout.strip()}]))

# %% [markdown]
# **The reel itself**, as the friend saw it (every twelfth frame, played at about real speed; small and without sound, to keep the notebook light).

# %%
import cv2
from pvd import viz


def reel_frames(t0=0.0, t1=None, step=6, width=200):
    cap = cv2.VideoCapture(str(SRC)); fps = cap.get(cv2.CAP_PROP_FPS); out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok or (t1 is not None and i / fps >= t1):
            break
        if i / fps >= t0 and i % step == 0:
            h, w = f.shape[:2]; out.append(cv2.cvtColor(cv2.resize(f, (width, int(round(h * width / w)) // 2 * 2)), cv2.COLOR_BGR2RGB))
        i += 1
    cap.release(); return np.stack(out), fps / step


fr, gfps = reel_frames(step=12, width=160)
display(viz.gif(fr, OUT / "reel.gif", fps=gfps, width=160, max_frames=len(fr)))

# %% [markdown]
# ## 1 · Frames every two seconds

# %%
def frame_at(t, crop=None, width=270):
    vf = f"crop={crop}," if crop else ""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(SRC), "-frames:v", "1", "-vf", f"{vf}scale={width}:-2", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True, check=True).stdout
    return plt.imread(__import__("io").BytesIO(raw), format="png")


ts = np.arange(0, 24, 2)
fig, ax = plt.subplots(2, 6, figsize=(15, 9))
for a, t in zip(ax.ravel(), ts):
    a.imshow(frame_at(t)); a.set_title(f"{t} s"); a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "frames.png", dpi=90); plt.show()

# %% [markdown]
# ## 2 · The detector, window by window
#
# The reel is cut into windows starting at 0, 5, 10, 15 and 20 s, each normalised exactly like the dataset (16 fps, 512 px short side, H.264), and never added to any manifest.
# The detector sees the first 1.5 s of each window (12 frames at 8 fps, a 256 px centre crop), as in notebooks 04-06.
# Two probes on V-JEPA 2 pooled tokens:
# * **A**: trained on the 637-clip manifest (ModelScope, CogVideo, SVD and real clips), exactly as notebook 05;
# * **B**: the same plus the 98 Sora and Kling clips, so it has seen 2024 generators.
#
# A score means little alone, so each is ranked against real clips scored out-of-fold (a model that never saw the clip's scene): "percentile among reals" = how many real clips look *less* fake.

# %%
rows = []
for start in np.arange(0, pr["duration"] - 2, 5.0):
    cid = f"fbreel_{int(start):02d}"
    dst = C.CLIPS / "single" / f"{cid}.mp4"
    if not dst.exists():
        data.normalise(SRC, dst, start=float(start))
    rows.append(data._row(SRC, dst, clip_id=cid, label="unknown", source="single", generator="unknown", group="single"))
win = pd.DataFrame(rows)
base = data.load_manifest(quick=False)
extra = pd.read_csv(data.EXTRA_MANIFEST)
unseen = extra[extra.source == "unseen"].reset_index(drop=True)


def feats(df):
    return np.stack([E.vjepa_pool(SimpleNamespace(**r)) for r in df.to_dict("records")])


Xb, Xu, Xw = feats(base), feats(unseen), feats(win)
yb = (base.label == "fake").to_numpy().astype(int)


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def real_ref(X, y, g):
    ri, fi = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    s = np.full(len(X), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(ri, groups=g[ri]):
        fit = np.r_[ri[tr], fi]
        s[ri[te]] = probe().fit(X[fit], y[fit]).predict_proba(X[ri[te]])[:, 1]
    return s[ri]


out = []
for name, X, y, g in [("A: 637 clips", Xb, yb, base.group.to_numpy()),
                      ("B: + 98 Sora/Kling", np.r_[Xb, Xu], np.r_[yb, np.ones(len(Xu), int)], np.r_[base.group.to_numpy(), unseen.group.to_numpy()])]:
    ref = real_ref(X, y, g)
    p = probe().fit(X, y).predict_proba(Xw)[:, 1]
    for c, pp in zip(win.clip_id, p):
        out.append({"probe": name, "window": f"{int(c[-2:])}-{int(c[-2:]) + 5} s", "P(fake)": pp, "percentile among reals": 100 * (ref < pp).mean(),
                    "flagged at 10% false alarms": pp > np.quantile(ref, 0.9), "flagged at 1% false alarms": pp > np.quantile(ref, 0.99)})
res = pd.DataFrame(out)
display(res.round(3))

# the flagged window as a clip, with probe B's score burnt in
pb = res[(res.probe == res.probe.unique()[-1]) & (res.window == "20-25 s")]["P(fake)"]
fr20, gfps20 = reel_frames(20, 25, step=6, width=200)
lab = f"20-25 s  P(fake) {float(pb.iloc[0]):.2f}" if len(pb) else "20-25 s"
fr20 = np.stack([cv2.putText(f.copy(), lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 60, 60), 2) for f in fr20])
display(viz.gif(fr20, OUT / "window_20_25.gif", fps=gfps20, width=200, max_frames=len(fr20)))

fig, ax = plt.subplots(figsize=(8, 3.2))
for k, (name, d) in enumerate(res.groupby("probe", sort=False)):
    ax.bar(np.arange(len(d)) + 0.38 * k, d["percentile among reals"], width=0.38, label=name)
ax.axhline(90, ls=":", c="r", label="10% false-alarm line"); ax.set_xticks(np.arange(5) + 0.19, d.window)
ax.set_ylabel("percentile among real clips"); ax.set_ylim(0, 100); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "windows.png", dpi=120); plt.show()

# %% [markdown]
# ## 3 · The bottle label, frame by frame
#
# A detector of motion does not read text. A person can: the whisky miniature appears at about 16 s and the creature takes it at about 20 s.
# Below: the bottle region once a second. Video generators often redraw text from frame to frame; a printed label keeps its words.

# %%
fig, ax = plt.subplots(1, 6, figsize=(15, 4))
for a, t in zip(ax, [16, 17, 18, 19, 20, 21]):
    a.imshow(frame_at(t, crop="300:620:390:850", width=200)); a.set_title(f"{t} s"); a.axis("off")
plt.suptitle("The bottle region (crop of the full frame)"); plt.tight_layout(); plt.savefig(OUT / "label.png", dpi=110); plt.show()

# %% [markdown]
# ## 4 · Lessons
#
# Run 2026-11-21/22. One reel, five windows: an example, not a rate.
#
# 1. **The first 20 seconds look like real video to the detector.** Probe B ranks the windows 0-20 s at the 32nd-81st percentile of real clips; probe A at the 2nd-76th. None is flagged.
# 2. **The last window is flagged.** 20-25 s (the creature takes the bottle and pulls back): probe B P(fake) 0.78, more fake-looking than 96% of real clips, flagged at a 10% false-alarm rate but not at 1%. With five windows each tested at 10%, a real reel gets at least one such flag about 41% of the time (ESTIMATE: 1 - 0.9^5, windows assumed independent), so this flag is weak evidence. Probe A, which never saw a 2024 generator, ranks it at the 87th percentile and does not flag it.
# 3. **The label does not give it away.** In full-resolution crops looked at outside this notebook (the cell above shows them scaled to 200 px), the miniature reads the same off-brand "JAEN BAERY" (a look-alike of a famous bourbon) in every frame from 16.6 to 19.8 s, with unreadable small print.
#    A first look at a low-resolution contact sheet suggested the name changed from frame to frame; the full-resolution crops show it does not. A stable parody label fits a joke prop as well as a generator.
# 4. **What remains (HYPOTHESIS):** real phone footage up to about the bottle drop, then either a puppet or an AI continuation from the last real frame. For the AI reading: the probe's flag on 20-25 s, the snow changing from grainy to smooth when the creature emerges, and the tartan scraps staying pixel-still while the snow around them changes. Against it: nothing here is conclusive, and the generator, if any, is not identified.
# 5. **What the detector cannot do here.** It sees 1.5 s per window, centre-cropped from a portrait video with text overlays, after Facebook's re-encode; it was trained on six generators and has never seen a hybrid of real and generated footage. A puppet filmed for real would look real to it. A 10%-false-alarm flag on one window of one reel is a reason to look closer, not a verdict.
#
# **The haggis itself** is not in question (see the introduction). Only the whisky is.
