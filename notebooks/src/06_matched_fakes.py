# %% [markdown]
# # 06 · Matched fakes: the same first frame, real vs generated
#
# **The problem.** Every comparison in 00-05 pits real clips against fakes that show *different things*: a lab table against a web video of a waterfall.
# A detector can win by recognising the content, the camera or the source, not the fakery.
#
# **The fix.** Give a generator the real clip's first frame and let it continue. Physics-IQ films each scene twice from the same start state (take 1 and take 2).
# Stable Video Diffusion XT (`scripts/generate_svd_matched.py`) continues the same switch frame. So for every scene we have:
#
# | clip | what it shows |
# |---|---|
# | real take 1 | what happened |
# | real take 2 | what happened again (the real noise floor) |
# | SVD-XT | what the generator thinks happens next |
#
# Same scene, same objects, same camera, same start. Only the motion differs.
#
# | section | question |
# |---|---|
# | 0 | The 12 pairs, and what still differs in format |
# | 1 | Look: real vs generated, side by side |
# | 2 | Do the detectors from 03-05, trained without these scenes, rank the SVD clip above its real twin? |
# | 3 | Lessons |
#
# **Caveat in advance.** SVD (from GenVidBench, web prompts) is one of the three training generators, so this is a *matched-content* test of a known generator family, not an unseen-generator test. 12 pairs: read counts, not decimals.

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.stats import binomtest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from pvd import config as C, data, embed as E, features as FT, jepa_surprise as J, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "06"; OUT.mkdir(parents=True, exist_ok=True)
CFG = J.SurpriseCfg("vitg", context=8, horizon=4, stride=2)      # same surprise settings as 02-05

# %% [markdown]
# ## 0 · The pairs
#
# `pair_id` links an SVD clip to its Physics-IQ scene; `group` is the scene. Every row of a held-out scene (both takes, every camera) is removed from training in section 2.

# %%
man = data.load_manifest(quick=False)
fake = man[man.source == "self_generated"].reset_index(drop=True)
held_groups = set(fake.group)
real = man[(man.source == "physics_iq") & man.group.isin(held_groups) & (man.perspective == "center")].reset_index(drop=True)
train = man[(man.source != "self_generated") & ~man.group.isin(held_groups)].reset_index(drop=True)
print(f"pairs: {len(fake)} SVD clips | held-out real takes: {len(real)} | training: {len(train)} clips "
      f"({(train.label == 'real').sum()} real, {(train.label == 'fake').sum()} fake)")
cols = ["scenario", "topic", "native_w", "native_h", "native_fps", "native_duration"]
display(pd.concat([real[real.take_num == 1][cols].assign(clip="real take 1").head(3), fake[cols].assign(clip="SVD-XT").head(3)]))
print("format still differs: real", real[["native_w", "native_h", "native_fps", "native_duration"]].iloc[0].to_dict(),
      "| SVD", fake[["native_w", "native_h", "native_fps", "native_duration"]].iloc[0].to_dict())

# %% [markdown]
# ## 1 · Look first
#
# Physics-IQ shows objects on a table, no people. Each row: real take 1 and the SVD continuation of the same first frame, in the common view every detector sees.

# %%
show = fake.head(3 if QUICK else 6)
for r in show.itertuples():
    tw = real[(real.pair_id == r.pair_id) & (real.take_num == 1)].iloc[0]
    clips = [FT.view_frames(tw, FT.COMMON)[0], FT.view_frames(r, FT.COMMON)[0]]
    display(viz.gif(viz.side_by_side(clips, [f"real: {tw.scenario}", "SVD-XT, same first frame"], height=200),
                    OUT / f"pair_{r.pair_id}.gif", fps=8, width=720))

# %% [markdown]
# ## 2 · Do the detectors rank the fake above its twin?
#
# Every detector is the same linear probe as in 05, trained on all manifest clips **except** the 12 held-out scenes and the SVD-XT clips.
# For each pair we ask one question: does the fake score higher than its real take 1? With 12 pairs, a detector at chance wins about 6.
# We also report the AUC of the 12 fakes against all held-out real takes (take 1 and 2), and the share of SVD clips above the 90th percentile of those reals.

# %%
def table(df):
    flow = FT.feature_table(df, FT.COMMON, "raft", use_mask=True)
    sur = J.surprise_for_manifest(df, CFG, FT.COMMON).drop(columns=["cfg"])
    t = flow.merge(sur, on="clip_id")
    cls = {r.clip_id: E.dino_cls(r) for r in tqdm(df.itertuples(), total=len(df), desc="dino")}
    vj = {r.clip_id: E.vjepa_pool(r) for r in tqdm(df.itertuples(), total=len(df), desc="vjepa")}
    return t, cls, vj

T_tr, CLS, VJ = table(train)
T_te, c2, v2 = table(pd.concat([real, fake], ignore_index=True)); CLS |= c2; VJ |= v2
SUR = [c for c in T_tr.columns if c.startswith("jepa_")]
SETS = {"format only": FT.NUISANCE_FEATURES, "flow physics": FT.PHYSICS_FEATURES, "surprise": SUR,
        "DINOv2-S mean CLS": "dino", "V-JEPA 2 pooled tokens": "vjepa"}

def X(t, key):
    s = SETS[key]
    if s == "dino":
        return np.stack([CLS[c].mean(0) for c in t.clip_id])
    if s == "vjepa":
        return np.stack([VJ[c] for c in t.clip_id])
    return t[s].to_numpy(float)

extra = [c for c in ["pair_id", "take_num", "source"] if c not in T_te.columns]
te = T_te.merge(pd.concat([real, fake])[["clip_id"] + extra], on="clip_id") if extra else T_te.copy()
y_tr = (T_tr.label == "fake").astype(int).values
y_te = (te.label == "fake").astype(int).values
rows, scores, models = [], {}, {}
for k in SETS:
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    m.fit(X(T_tr, k), y_tr); models[k] = m
    s = m.predict_proba(X(te, k))[:, 1]
    scores[k] = s
    d = te.assign(s=s)
    f = d[d.label == "fake"].set_index("pair_id").s
    t1 = d[(d.label == "real") & (d.take_num == 1)].set_index("pair_id").s
    wins = int((f > t1.reindex(f.index)).sum())
    thr = np.quantile(d[d.label == "real"].s, 0.9)
    rows.append({"detector": k, "fake > its twin": f"{wins} / {len(f)}", "p (binomial, vs 6/12)": binomtest(wins, len(f), 0.5).pvalue,
                 "AUC vs all held-out reals": ST.auc(y_te, s), "SVD above reals' 90th pct": (f > thr).mean(),
                 "median fake score": f.median(), "median real score": d[d.label == "real"].s.median()})
res = pd.DataFrame(rows).set_index("detector")
display(res.round(3))

# %%
fig, ax = plt.subplots(1, len(SETS), figsize=(3.2 * len(SETS), 3.4), sharey=True)
for a, k in zip(ax, SETS):
    d = te.assign(s=scores[k])
    for pid in fake.pair_id:
        r1 = d[(d.pair_id == pid) & (d.label == "real") & (d.take_num == 1)].s
        f1 = d[(d.pair_id == pid) & (d.label == "fake")].s
        if len(r1) and len(f1):
            a.plot([0, 1], [r1.iloc[0], f1.iloc[0]], "-o", color=viz.FAKE_C if f1.iloc[0] > r1.iloc[0] else "grey", alpha=0.7)
    a.set(xticks=[0, 1], xticklabels=["real take 1", "SVD-XT"], title=k, xlim=(-0.3, 1.3))
ax[0].set_ylabel("fake probability"); plt.suptitle("Each line is one scene: red = the fake scored higher than its real twin", y=1.02)
plt.tight_layout(); plt.savefig(OUT / "paired.png", dpi=120, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 2b · Remove the format difference: real takes re-encoded the way SVD writes its files
#
# Section 0 showed the pairs still differ in format: the real takes are 3840 × 2160 at 16 fps for 5 s, the SVD clips 1024 × 576 at 8 fps for 3.1 s, H.264 at about 195 kb/s.
# If "format only" separates them, nothing above proves a detector saw the motion.
# So we re-encode every held-out real take to exactly the SVD file format (first 25 frames at 8 fps, 1024 × 576, H.264 at 195 kb/s) and score these copies with the **same trained detectors**.
# Now the only difference left inside a pair is what happens after the first frame.

# %%
import subprocess
from pvd.data import _clip_id, _row, normalise

FMT = C.CLIPS / "svd_format"; FMT.mkdir(parents=True, exist_ok=True)
fm_rows = []
for r in real.itertuples():
    mid = FMT / f"{r.clip_id}_svdfmt_src.mp4"
    if not mid.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", r.src_path, "-vf", "fps=8,scale=1024:576:flags=bicubic,format=yuv420p",
                        "-frames:v", "25", "-c:v", "libx264", "-b:v", "195k", "-an", str(mid)], check=True)
    cid = _clip_id("svdformat", r.clip_id)
    dst = FMT / f"{cid}.mp4"
    if not dst.exists():
        normalise(mid, dst)
    row = _row(mid, dst, **{k: getattr(r, k) for k in ["label", "generator", "scenario", "scenario_id", "take_num", "perspective",
                                                        "topic", "keywords", "caption", "group", "pair_id"]})
    row.update(clip_id=cid, source="physics_iq+svdformat")
    fm_rows.append(row)
fm = pd.DataFrame(fm_rows)
display(fm[["scenario", "take_num", "native_w", "native_h", "native_fps", "native_duration"]].head(3))

T_fm, c3, v3 = table(fm); CLS |= c3; VJ |= v3
extra = [c for c in ["pair_id", "take_num", "source"] if c not in T_fm.columns]
te2 = pd.concat([T_fm.merge(fm[["clip_id"] + extra], on="clip_id") if extra else T_fm,
                 te[te.label == "fake"]], ignore_index=True)
y2 = (te2.label == "fake").astype(int).values
rows2 = []
for k in SETS:
    s2 = models[k].predict_proba(X(te2, k))[:, 1]
    d = te2.assign(s=s2)
    f = d[d.label == "fake"].set_index("pair_id").s
    t1 = d[(d.label == "real") & (d.take_num == 1)].set_index("pair_id").s
    wins = int((f > t1.reindex(f.index)).sum())
    thr = np.quantile(d[d.label == "real"].s, 0.9)
    rows2.append({"detector": k, "fake > its format-matched twin": f"{wins} / {len(f)}", "p (binomial)": binomtest(wins, len(f), 0.5).pvalue,
                  "AUC vs format-matched reals": ST.auc(y2, s2), "SVD above reals' 90th pct": (f > thr).mean(),
                  "median real score (was)": res.loc[k, "median real score"], "median real score (now)": d[d.label == "real"].s.median()})
res2 = pd.DataFrame(rows2).set_index("detector")
display(res2.round(3))

# %% [markdown]
# ## 3 · Lessons
#
# Written from the run of 2026-11-21 (12 scenes, SVD-XT seed 0, one sample per scene). The cell below prints this run's numbers.
#
# 1. **"Matched" was not matched until the files were.** With the same first frame but SVD's own file format, *format alone* wins 12 of 12 pairs (AUC 1.000). Every detector number in the first table is therefore uninterpretable on its own.
# 2. **After re-encoding the real takes the way SVD writes its files, format alone is at chance** (8 / 12, AUC 0.538). That check is what makes the second table worth reading.
# 3. **Two detectors still separate real from generated motion:** V-JEPA 2 pooled tokens (11 / 12 pairs, AUC 0.898) and, here, **flow physics** (11 / 12, AUC 0.871). Binomial p = 0.006 for 11 / 12 against chance.
#    Surprise (9 / 12, AUC 0.693) and DINOv2 frame features (8 / 12, AUC 0.545) do not reach significance with 12 pairs; DINOv2 sees single frames, and a continuation of the same first frame looks like the real scene frame by frame.
# 4. **Flow physics works here and failed in 03 and 05.** In 03-05 it had to generalise to new content, new sources and new generators, and averaged AUC 0.50. Here content and camera are fixed and the generator family (SVD) is in training. HYPOTHESIS: hand-built motion statistics are sensitive to *how* things move, but also to *what* is filmed; matching the content removes the second. Testing it needs a generator outside training (e.g. CogVideoX or Wan image-to-video) on the same frames.
# 5. **What this does not show.** 12 pairs from one seed of one generator that the probes were trained on. It does not show that V-JEPA or flow physics catch an unseen generator on matched content; that is the next run (same script, another model).

# %%
print(res.round(3).to_string())
print(res2.round(3).to_string())
