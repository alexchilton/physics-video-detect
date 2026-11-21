# %% [markdown]
# # Images 01 · Fake or JPEG? What an AI-image detector learns from a famous benchmark
#
# **The problem.** "Is this picture AI-generated?" is asked about news photos, insurance claims, dating profiles and ID documents.
# Detectors are trained and compared on public benchmarks. **GenImage** (NeurIPS 2023, about 1.3 million generated images from 8 generators, real images from ImageNet) is one of the most cited.
#
# **The claim to test.** Grommelt et al. 2024 ("Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets") found that in GenImage every *real* image is a JPEG and every *generated* image is a PNG, with different sizes as well, and that detectors learn the file format instead of the generation.
# We measure that ourselves on the 35,000-image Tiny GenImage, then on a version built to remove the bias, then with our own control that removes format *and* size.
#
# | section | question |
# |---|---|
# | 0 | What is in the data? |
# | 1 | Toy: what does JPEG leave in an image? |
# | 2 | A detector that never looks at the picture: file facts only |
# | 3 | A detector that only measures compression: blockiness |
# | 4 | A real detector (frozen CLIP + linear probe, the UnivFD recipe), on the biased set, on equalised images, on the "unbiased" set |
# | 5 | Which generators survive? |
# | 6 | Lessons |
#
# Same family of leak as the video frame rate in this repository's main project, the DFDC header field, and the silence in ASVspoof (voice tutorial 01).

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_PER = 150 if QUICK else 500          # images per generator and class used for the CLIP probe
N_BOOT = 200 if QUICK else 1000

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from pvd import config as C, images as I, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "images01"; OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0 · The data
#
# | set | what | images |
# |---|---|---|
# | Tiny GenImage | 7 generators (BigGAN, VQDM, SD 1.5, Wukong, ADM, GLIDE, Midjourney); each folder has its own 2,500 generated and 2,500 real ImageNet images, split 2,000 train / 500 val | 35,000 |
# | Unbiased Tiny GenImage | the same generators, every image saved as JPEG; 5,828 real ImageNet images in one folder | 23,328 |
#
# Both are on Kaggle under CC BY-NC-SA 4.0; the real images are ImageNet's.
# Columns: `generator`, `split`, `label` (1 = generated), `group` (= generator folder; a generator and its own real images move together in leave-one-generator-out).

# %%
tiny = I.tiny_rows()
unb = I.unbiased_rows()
print(f"Tiny GenImage {len(tiny)} files | Unbiased {len(unb)} files")
display(tiny.groupby(["generator", "split", "label"]).size().unstack([1, 2]))
display(tiny.sample(4, random_state=0)[["generator", "split", "label", "path"]])

# %%
rng = np.random.default_rng(0)
fig, axs = plt.subplots(2, 7, figsize=(17, 5.2))
for j, g in enumerate(I.GEN_NAMES.values()):
    for i, lab in enumerate([0, 1]):
        p = tiny[(tiny.generator == g) & (tiny.label == lab)].path.iloc[3]
        im = I.load_rgb(p); axs[i, j].imshow(im); axs[i, j].axis("off")
        axs[i, j].set_title(f"{g}\n{'real' if lab == 0 else 'generated'} {im.shape[1]}×{im.shape[0]}", fontsize=8)
plt.suptitle("one real and one generated image per generator folder (sizes in the titles)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 1 · Toy: what JPEG leaves behind
#
# JPEG cuts an image into 8 × 8 pixel blocks and throws away fine detail in each block separately. Two traces follow:
# * **block borders**: neighbouring pixels on either side of a block edge disagree a little more than pixels inside a block;
# * **a comb in the DCT coefficients**: values are rounded to multiples of a quantisation step, so their histogram has gaps.
#
# One generated image (a PNG, never compressed), saved again as JPEG at quality 90:

# %%
src = I.load_rgb(tiny[(tiny.generator == "GLIDE") & (tiny.label == 1)].path.iloc[0])
g = np.asarray(Image.fromarray(src).convert("L")).astype(np.float32)
buf = io.BytesIO(); Image.fromarray(g.astype(np.uint8)).save(buf, "JPEG", quality=90)
gj = np.asarray(Image.open(buf)).astype(np.float32)
def residual(x):
    import cv2
    return x - cv2.GaussianBlur(x, (0, 0), 1.0)
def dct_coeff(x, u=0, v=1):
    from scipy.fft import dctn
    h, w = (np.array(x.shape) // 8) * 8
    b = x[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3) - 128
    return dctn(b, axes=(2, 3), norm="ortho")[..., u, v].ravel()
fig, axs = plt.subplots(2, 3, figsize=(14, 7))
for row, (x, name) in enumerate([(g, "PNG (never compressed)"), (gj, "same image, JPEG quality 90")]):
    axs[row, 0].imshow(x[:64, :64], cmap="gray"); axs[row, 0].set_title(f"{name}: 64×64 corner")
    r = np.abs(residual(x))[:64, :64]
    axs[row, 1].imshow(r, cmap="magma"); axs[row, 1].set_title(f"high-pass residual · blockiness {I.blockiness(x):.2f}")
    for k in range(0, 64, 8):
        axs[row, 1].axvline(k - 0.5, color="c", lw=0.4); axs[row, 1].axhline(k - 0.5, color="c", lw=0.4)
    axs[row, 2].hist(dct_coeff(x), bins=np.arange(-60, 61, 1), color="#4a5568"); axs[row, 2].set_title("DCT coefficient (0,1) of every 8×8 block")
    for a in axs[row, :2]: a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** After JPEG the DCT histogram is a comb (only multiples of the quantisation step survive), and the residual shows the 8-pixel grid.
# A detector can see either trace without knowing anything about how images are generated.

# %% [markdown]
# ## 2 · A detector that never looks at the picture
#
# Eight numbers read from the file: PNG or JPEG, width, height, aspect ratio, square or not, bytes per pixel, JPEG quantisation step.
# Logistic regression, **leave-one-generator-out** (train on 6 generator folders, test on the 7th), so each score is on a generator the model never saw.

# %%
def facts(df):
    return pd.DataFrame([I.file_facts(p) for p in tqdm(df.path, desc="file facts")], index=df.index)
F_t = facts(tiny); F_u = facts(unb)
display(pd.concat([tiny[["label"]], F_t], axis=1).groupby("label")[I.FACTS].median().rename(index={0: "real", 1: "generated"}).round(3))
display(pd.concat([unb[["label"]], F_u], axis=1).groupby("label")[I.FACTS].median().rename(index={0: "real", 1: "generated"}).round(3))

def logo(X, df, model=lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))):
    """Leave-one-generator-out out-of-fold scores."""
    s = np.full(len(df), np.nan)
    for g in df.group.unique():
        te = (df.group == g).to_numpy()
        s[te] = model().fit(X[~te], df.label[~te]).predict_proba(X[te])[:, 1]
    return s

def per_gen(df, s, name):
    rows = [{"detector": name, "generator": "all", "AUC": ST.auc(df.label, s)}]
    for g in sorted(df.generator.unique()):
        m = (df.generator == g).to_numpy()
        if df.label[m].nunique() == 2:
            rows.append({"detector": name, "generator": g, "AUC": ST.auc(df.label[m], s[m])})
    return rows

res = per_gen(tiny, logo(F_t[I.FACTS].to_numpy(float), tiny), "file facts (8 numbers)")
res += per_gen(tiny, logo(F_t[["is_png"]].to_numpy(float), tiny), "PNG or not (1 number)")
res += per_gen(tiny, logo(F_t[["width", "height", "aspect", "square"]].to_numpy(float), tiny), "size only (4 numbers)")

# %% [markdown]
# On the unbiased set there are no per-generator real images, so the test is: train the file-facts model on Tiny GenImage, score the unbiased images.

# %%
m_f = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(F_t[I.FACTS].to_numpy(float), tiny.label)
s_u = m_f.predict_proba(F_u[I.FACTS].to_numpy(float))[:, 1]
res += per_gen(unb.assign(group=unb.generator), s_u, "file facts, trained on Tiny, scored on Unbiased")
s_u2 = logo(F_u[["width", "height", "aspect", "square"]].to_numpy(float),
            unb.assign(group=np.where(unb.label == 1, unb.generator, "real_" + (np.arange(len(unb)) % 7).astype(str))))
res += per_gen(unb, s_u2, "size only, fitted on Unbiased (leave-one-generator-out)")
R = pd.DataFrame(res)
display(R.pivot(index="detector", columns="generator", values="AUC").round(3))

# %% [markdown]
# **How to read it.** These detectors cannot see a single pixel. If they score near 1.0, the benchmark can be "solved" by reading the file, and any pixel detector trained on it may have learned the same thing.
# The unbiased rows ask two questions: does the format shortcut stop working (it should, everything is JPEG), and does a *size* shortcut remain?

# %% [markdown]
# ## 3 · Only compression: blockiness
#
# One number per image from section 1's grid measure, computed on the pixels. It knows nothing about content.

# %%
def blk(df):
    return np.array([I.blockiness(np.asarray(Image.open(p).convert("L"))) for p in tqdm(df.path, desc="blockiness")])
B_t = blk(tiny)
res2 = per_gen(tiny, logo(B_t[:, None], tiny), "blockiness (1 number from pixels)")
display(pd.DataFrame(res2).set_index("generator").AUC.round(3).to_frame("blockiness AUC").T)
fig, ax = plt.subplots(figsize=(8, 3))
for lab, c, n in [(0, viz.REAL_C, "real (ImageNet JPEG q96)"), (1, viz.FAKE_C, "generated (PNG)")]:
    ax.hist(B_t[tiny.label == lab], bins=80, range=(0.9, 1.3), alpha=0.6, color=c, label=n, density=True)
ax.set(xlabel="blockiness (1 = no JPEG grid)", title="Tiny GenImage: one compression number"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4 · A real detector: frozen CLIP + linear probe (UnivFD)
#
# Ojha et al. (CVPR 2023, "Towards Universal Fake Image Detectors") showed that a linear classifier on frozen CLIP ViT-L/14 features generalises to unseen generators better than a CNN trained end to end.
# We train it leave-one-generator-out on Tiny GenImage and score it three ways:
#
# | test | what changes | what it shows |
# |---|---|---|
# | A · as distributed | nothing | the benchmark number |
# | B · equalised | every image (real and generated) centre-cropped, resized to 224, saved as JPEG q96; train and test alike | the score once format and size cannot help |
# | C · unbiased set | probe trained on A's images, tested on the Unbiased Tiny GenImage | does the A-trained probe survive when every image is JPEG |
#
# A random subset of 500 images per generator and class (150 in QUICK mode) keeps it to minutes on a laptop.

# %%
sub = tiny.groupby(["generator", "label"], group_keys=False).apply(lambda d: d.sample(N_PER, random_state=0)).reset_index(drop=True)
sub_u = unb.groupby("generator", group_keys=False).apply(lambda d: d.sample(min(len(d), N_PER), random_state=0)).reset_index(drop=True)
X_a = I.cached_clip(f"tiny_raw_{N_PER}", sub.path.tolist())
X_b = I.cached_clip(f"tiny_equal_{N_PER}", sub.path.tolist(), transform=I.equalise)
X_c = I.cached_clip(f"unbiased_raw_{N_PER}", sub_u.path.tolist())
probe = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
res3 = per_gen(sub, logo(X_a, sub, probe), "A · CLIP probe, as distributed")
res3 += per_gen(sub, logo(X_b, sub, probe), "B · CLIP probe, equalised (crop 224 + JPEG q96)")
s_c = probe().fit(X_a, sub.label).predict_proba(X_c)[:, 1]
res3 += per_gen(sub_u, s_c, "C · probe trained on A, tested on Unbiased")
s_c2 = probe().fit(X_b, sub.label).predict_proba(I.cached_clip(f"unbiased_equal_{N_PER}", sub_u.path.tolist(), transform=I.equalise))[:, 1]
res3 += per_gen(sub_u, s_c2, "C' · probe trained on B, tested on Unbiased equalised")
R3 = pd.DataFrame(res3)
tab3 = R3.pivot(index="detector", columns="generator", values="AUC")
display(tab3.round(3))
for name, s, d in [("A", logo(X_a, sub, probe), sub), ("B", logo(X_b, sub, probe), sub)]:
    a, lo, hi = ST.bootstrap_ci(ST.auc, d.label.to_numpy(), s, np.arange(len(d)), N_BOOT)
    print(f"{name}: pooled AUC {a:.3f} [{lo:.3f}, {hi:.3f}] (bootstrap over images; the 7 per-generator AUCs above are the honest spread)")

# %% [markdown]
# ## 5 · Which generators survive?

# %%
order = [c for c in tab3.columns if c != "all"]
fig, ax = plt.subplots(figsize=(12, 3.6))
xs = np.arange(len(order))
for i, (row, c) in enumerate(zip(tab3.index, ["#2b6cb0", "#2f855a", "#d69e2e", "#805ad5"])):
    ax.bar(xs + (i - 1.5) * 0.2, tab3.loc[row, order], width=0.2, color=c, label=row)
ax.set_xticks(xs, order); ax.axhline(0.5, ls=":", color="k"); ax.set_ylim(0.3, 1.02)
ax.set(ylabel="AUC on the held-out generator", title="CLIP probe: does the score survive when format and size are taken away?"); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
R_all = pd.concat([R, pd.DataFrame(res2), R3]); R_all.to_csv(OUT / "auc.csv", index=False)

# %% [markdown]
# ## 6 · Lessons
#
# Computed from the tables above.

# %%
t = pd.concat([R, pd.DataFrame(res2), R3]).query("generator == 'all'").set_index("detector").AUC
for k, v in t.items():
    print(f"{v:.3f}  {k}")

# %% [markdown]
# 1. **Read the file before the pixels.** If file facts alone score near 1.0, the benchmark measures the pipeline that produced the files, not the generator.
# 2. **"Unbiased" is a claim to check.** Removing one leak (format) can leave another (size, aspect ratio). Measure each with a detector that can only see that one thing.
# 3. **Equalise both classes the same way, then train.** Centre-crop, resize, one JPEG setting for everything. The score that survives is the one to trust; the drop is how much was leak.
# 4. **A frozen foundation model is a strong, cheap baseline.** A linear probe on CLIP features needs no GPU training; compare everything else against it.
# 5. **Report the generators separately.** Seven held-out generators give seven numbers; their spread is the answer to "will it work on the next one?".
#
# ## Caveats
#
# * Tiny GenImage is a 2.6% sample of GenImage; Grommelt et al. used the full set and trained ResNet-50 and Swin-T.
# * The CLIP probe uses 500 images per generator and class (150 in QUICK mode), not all 2,500.
# * Equalising also removes genuine generator traces (high-frequency detail lost by resizing and JPEG); the B row is a lower bound for an honest detector, not the truth.
# * Midjourney images in GenImage were collected from the web, not generated by the authors; their file history is unknown.
