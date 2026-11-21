# %% [markdown]
# # DFDC 03 · The real winner's model, and does it catch other kinds of fake?
#
# **The question.** Notebook 02 trained a toy version. Here we load the **actual 1st-place model** (Selim Seferbekov's EfficientNet-B7, seed 111, MIT licence) and ask three things:
#
# | section | question |
# |---|---|
# | 1 | How does it score our 400 sample videos? |
# | 2 | Where does it look, compared with the true swap region? |
# | 3 | **Does a face-swap detector catch fully generated people** (Sora, Kling, text-to-video models), or only face swaps? |
#
# Section 3 is the bridge to the rest of this repository. A DFDC fake is a real video with one face replaced. A Sora video is generated from nothing: every pixel, including the face, comes from the model.
# If the winner only learned "blending seams around a swapped face", it has nothing to find in a fully generated face.
#
# **Safety note on loading the weights.** The checkpoint is a Python pickle, which can run code when loaded. We read its opcodes first (only tensors, an OrderedDict and one numpy float) and load it with `torch.load(weights_only=True)` and exactly those types allowed; see `pvd.dfdc.load_winner`.
#
# One of the winner's seven models is used; the winner averaged all seven.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_BOOT = 300 if QUICK else 2000

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from tqdm.auto import tqdm

from pvd import config as C, data, dfdc as D, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "dfdc03"; OUT.mkdir(parents=True, exist_ok=True)
model = D.load_winner()
print("loaded; parameters:", f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

# %% [markdown]
# ## 1 · The winner on our 400 sample videos
#
# 32 face crops per video at 380 px (as the winner used), one P(fake) per crop, the winner's "confident strategy" to make one video score.
#
# **Read this score with care.** The 400 sample videos are part of the DFDC training set, and the winner trained on that set. So this is a score on data the model has probably seen: an upper bound, not a test.
# It is here to check that our face crops and preprocessing match what the model expects. A broken pipeline would score near chance even on training data.

# %%
meta = D.load_meta()
if QUICK:
    meta = pd.concat([meta[meta.label == 0].head(10), meta[meta.label == 1].head(20)]).reset_index(drop=True)
frame_p = {}
for r in tqdm(meta.itertuples(), total=len(meta), desc="winner on sample"):
    d = D.cached_faces(r.name, r.path)
    frame_p[r.name] = D.winner_predict(model, d["crops"])
meta["p_mean"] = [float(np.mean(frame_p[n])) if len(frame_p[n]) else 0.5 for n in meta.name]
meta["p_confident"] = [D.agg_confident(frame_p[n]) if len(frame_p[n]) else 0.5 for n in meta.name]
rows = []
for col in ["p_mean", "p_confident"]:
    a, lo, hi = ST.bootstrap_ci(ST.auc, meta.label.to_numpy(), meta[col].to_numpy(), meta.group.to_numpy(), N_BOOT)
    rows.append({"aggregation": col[2:], "AUC": a, "lo": lo, "hi": hi, "log loss": D.log_loss(meta.label, np.clip(meta[col], 0.01, 0.99)),
                 "accuracy @ 0.5": float(((meta[col] > 0.5) == meta.label).mean())})
display(pd.DataFrame(rows).round(3))
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(meta.loc[meta.label == 0, "p_confident"], bins=20, range=(0, 1), alpha=0.6, color=viz.REAL_C, label="real")
ax.hist(meta.loc[meta.label == 1, "p_confident"], bins=20, range=(0, 1), alpha=0.6, color=viz.FAKE_C, label="fake")
ax.set(xlabel="winner's video P(fake)", title="DFDC sample (probably seen in training)"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2 · Where does the winner look?
#
# The same test as notebook 02, section 4: the share of Grad-CAM heat on the 20% most-changed pixels (fake − original), against the 20% a blind model would score, and against a randomised-weights copy.

# %%
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
DEV = next(model.parameters()).device
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def tt(x):
    return ((torch.from_numpy(x[None]).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD).to(DEV)
import copy
model_r = copy.deepcopy(model); torch.nn.init.normal_(model_r.fc.weight, std=0.01)
layer = lambda m: [m.encoder.conv_head]
pairs = meta[(meta.label == 1) & meta.original_in_sample].reset_index(drop=True)
res, shown = [], 0
for r in tqdm(pairs.itertuples(), total=len(pairs), desc="CAM vs swap"):
    fr_f, _ = D.read_frames(r.path, 4); fr_o, _ = D.read_frames(D.VIDEOS / r.original, 4)
    for a, b in zip(fr_f[1:3], fr_o[1:3]):
        faces = D.detect(b)
        if not len(faces) or a.shape != b.shape:
            continue
        cf, _ = D.crop(a, faces[0], 380); co, _ = D.crop(b, faces[0], 380)
        diff = np.abs(cf.astype(int) - co.astype(int)).sum(-1).astype(float)
        region = diff >= np.quantile(diff, 0.8)
        cams = []
        for m in (model, model_r):
            with GradCAM(model=m, target_layers=layer(m)) as cam:
                cams.append(cam(input_tensor=tt(cf), targets=[BinaryClassifierOutputTarget(1)])[0])
        share = [float(c[region].sum() / (c.sum() + 1e-9)) for c in cams]
        res.append({"video": r.name, "P(fake)": float(D.winner_predict(model, cf[None])[0]), "CAM share on swap": share[0],
                    "random-weights share": share[1], "corr(CAM, random CAM)": float(np.corrcoef(cams[0].ravel(), cams[1].ravel())[0, 1])})
        if shown < 4:
            fig, axs = plt.subplots(1, 4, figsize=(12, 3))
            axs[0].imshow(co); axs[0].set_title("original"); axs[1].imshow(cf); axs[1].set_title(f"fake, P = {res[-1]['P(fake)']:.2f}")
            axs[2].imshow(diff, cmap="magma"); axs[2].set_title("the swap")
            axs[3].imshow(cf); axs[3].imshow(cams[0], cmap="jet", alpha=0.45); axs[3].set_title(f"winner's Grad-CAM: {share[0]:.0%} on swap")
            for q in axs: q.axis("off")
            plt.tight_layout(); plt.show(); shown += 1
cam_df = pd.DataFrame(res)
display(cam_df[["CAM share on swap", "random-weights share", "corr(CAM, random CAM)"]].describe().loc[["count", "25%", "50%", "75%"]].round(2))
cam_df.to_csv(OUT / "winner_cam_vs_swap.csv", index=False)

# %% [markdown]
# ## 3 · Fully generated people: does the face-swap winner catch them?
#
# Clips from the main project (all re-encoded the same way: ≤ 5 s, 512 px short side, H.264):
#
# | group | label | what |
# |---|---|---|
# | Vript, people topic | real | web video of people (YouTube) |
# | GenVidBench, people topic | generated | ModelScope, CogVideo, SVD (2023 models) |
# | Sora | generated | OpenAI's 2024 demo clips |
# | Kling | generated | 2024 user clips |
#
# Only clips where the face detector finds a face in at least 8 of 32 frames are scored; the counts are printed. A clip with a tiny or distant face is not what this model was built for.

# %%
man = pd.concat([pd.read_csv(C.MANIFEST), pd.read_csv(data.EXTRA_MANIFEST)], ignore_index=True)
cand = pd.concat([
    man[(man.source == "vript") & (man.topic == "people")].assign(set="real · Vript people"),
    man[(man.source == "vript") & (man.topic != "people")].assign(set="real · Vript other topics"),
    man[(man.source == "genvidbench") & (man.topic == "people")].assign(set="generated · GenVidBench people"),
    man[man.generator == "sora"].assign(set="generated · Sora"),
    man[man.generator.isin(["kling_i2v", "kling_t2v"])].assign(set="generated · Kling"),
], ignore_index=True)
if QUICK:
    cand = cand.groupby("set").head(4)
rows, keep = [], {}
for r in tqdm(cand.itertuples(), total=len(cand), desc="faces + winner"):
    d = D.cached_faces(f"main_{r.clip_id}", C.ROOT / r.path)
    n = len(d["crops"])
    p = D.winner_predict(model, d["crops"]) if n >= 8 else np.zeros(0)
    rows.append({"clip_id": r.clip_id, "set": r.set, "label": int(r.label == "fake"), "faces": n,
                 "p": D.agg_confident(p) if n >= 8 else np.nan, "caption": str(r.caption)[:60]})
    if n >= 8:
        keep[r.clip_id] = d
gen = pd.DataFrame(rows)
display(gen.groupby("set").agg(clips=("clip_id", "size"), with_faces=("p", lambda s: s.notna().sum()),
                               median_P_fake=("p", "median"), flagged_at_0_5=("p", lambda s: float((s.dropna() > 0.5).mean()) if s.notna().any() else np.nan)).round(3))

# %%
sc = gen.dropna(subset=["p"])
real = sc[sc.label == 0]
rows = []
for s in sorted(sc[sc.label == 1].set.unique()):
    d = pd.concat([real, sc[sc.set == s]])
    a, lo, hi = ST.bootstrap_ci(ST.auc, d.label.to_numpy(), d.p.to_numpy(), d.clip_id.to_numpy(), N_BOOT)
    rows.append({"generated set": s, "n": int((sc.set == s).sum()), "AUC vs real Vript clips": a, "lo": lo, "hi": hi})
gtab = pd.DataFrame(rows); display(gtab.round(3)); gtab.to_csv(OUT / "generated_people_auc.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 3.4))
order = sorted(sc.set.unique())
for i, s in enumerate(order):
    v = sc[sc.set == s].p
    ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), s=14,
               color=viz.REAL_C if s.startswith("real") else viz.FAKE_C, alpha=0.7)
ax.set_yticks(range(len(order)), order); ax.axvline(0.5, ls=":", color="k")
ax.set(xlabel="1st-place model's video P(fake)", title="a face-swap detector on real and fully generated people"); plt.tight_layout(); plt.show()

# %% [markdown]
# Example faces, with the model's score: two generated clips from each set.
# Real Vript clips show private people from YouTube, so their faces are not displayed; their scores are in the tables above.

# %%
show = sc[sc.label == 1].groupby("set").head(2)
fig, axs = plt.subplots(1, len(show), figsize=(2.6 * len(show), 3))
for a, r in zip(np.atleast_1d(axs), show.itertuples()):
    a.imshow(keep[r.clip_id]["crops"][len(keep[r.clip_id]["crops"]) // 2]); a.axis("off")
    a.set_title(f"{r.set.split(' · ')[1]}\nP = {r.p:.2f}", fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4 · What this says
#
# Computed from the tables above.

# %%
print(f"DFDC sample (probably seen in training): AUC {ST.auc(meta.label, meta.p_confident):.3f}")
for _, r in gtab.iterrows():
    print(f"{r['generated set']:32s} AUC {r['AUC vs real Vript clips']:.3f} [{r.lo:.2f}, {r.hi:.2f}] vs real Vript clips, n = {r.n}")
print(f"real Vript clips flagged at 0.5: {(real.p > 0.5).mean():.0%} of {len(real)}")

# %% [markdown]
# **How to read it.**
# * An AUC near 0.5 on a generated set means the face-swap detector sees nothing special in those faces: it learned *face-swap* artefacts, not *generated-video* artefacts.
# * An AUC well above 0.5 means some of what it learned (texture, smoothness, compression of synthetic faces) carries over.
# * A high flag rate on real Vript clips means it confuses web compression or filters with manipulation: the failure that cost every DFDC team on the private set.
#
# ## Lessons
#
# 1. **A detector is defined by its training fakes.** The DFDC winner was trained on face swaps; whatever section 3 shows for Sora and Kling is a measurement of how far that carries.
# 2. **"State of the art on benchmark X" says nothing about fake type Y.** This is the DFDC shake-up again: 0.198 on DFDC-style fakes, near a coin on real internet video.
# 3. **Explanations must be tested against ground truth.** The swap region gives one here; for generated video there is no such map, which is why the main project labels its heatmaps "prediction error, not manipulation location".
# 4. **Loading other people's models is a security decision.** Pickled checkpoints can execute code; inspect them and load weights only.
#
# ## Caveats
#
# * One of the winner's seven seeds; the full ensemble would score somewhat better.
# * The DFDC sample is probably inside the winner's training data (section 1).
# * Generated and real clips in section 3 differ in more than "generated": resolution, compression, framing. Section 3 measures transfer, not why it fails.
# * Faces are detected with YuNet, not MTCNN; crops use a 30% margin, the winner's inference used about 33%.
