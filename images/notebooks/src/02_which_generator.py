# %% [markdown]
# # Images 02 · Which model made it? Generator attribution, and the generator nobody has seen
#
# **The problem.** "Is it fake?" is not always the question. A newsroom, a court or a platform often needs "*which* tool made it?": to contact the vendor, to check its watermark, to link two images to one campaign.
# That is **attribution**: a classifier with one class per known generator (plus "real").
# Its weak point is the generator that is not in the list. A closed-set classifier must answer with one of the names it knows.
#
# | section | question |
# |---|---|
# | 0 | The data: seven generators and real photos, format and size equalised |
# | 1 | Closed set: how well does a linear probe on CLIP name the generator? (confusion matrix) |
# | 2 | How much of it was the file format? (raw files vs equalised) |
# | 3 | Open set: leave one generator out. Does the classifier notice, or does it name a wrong one? |
# | 4 | Same generators, different files: transfer to the Unbiased GenImage copies |
# | 5 | Lessons |
#
# **Features.** The frozen CLIP ViT-L/14 image embeddings from images 01 (cached), on images re-encoded to 224 px JPEG quality 96 ("equalised"), so the file format and image size that solved GenImage in images 01 are gone.

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_PER = 500                            # must match the images 01 cache (500 per generator and class)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import config as C, images as I, stats as ST
C.seed_everything()
OUT = C.OUTPUTS / "images02"; OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0 · The data
#
# Tiny GenImage: for each of 7 generators, 500 generated images and 500 real ImageNet photos (the same draw as images 01). The class is the generator for generated images and `real` for photos.
#
# | generator | kind | year |
# |---|---|---|
# | BigGAN | GAN | 2018 |
# | ADM | diffusion (pixel space) | 2021 |
# | GLIDE | diffusion (pixel space), text-guided | 2021 |
# | VQDM | vector-quantised diffusion | 2022 |
# | SD 1.5 | latent diffusion | 2022 |
# | Wukong | latent diffusion (Chinese SD variant) | 2022 |
# | Midjourney | commercial, unknown architecture | 2022-23 |

# %%
tiny = I.tiny_rows()
sub = pd.concat([d.sample(N_PER, random_state=0) for _, d in tiny.groupby(["generator", "label"])]).reset_index(drop=True)
X_eq = I.cached_clip(f"tiny_equal_{N_PER}", sub.path.tolist(), transform=I.equalise)
X_raw = I.cached_clip(f"tiny_raw_{N_PER}", sub.path.tolist())
assert len(X_eq) == len(sub) == len(X_raw)
sub["cls"] = np.where(sub.label == 1, sub.generator, "real")
NAMES = {"BigGAN": "BigGAN", "ADM": "ADM", "GLIDE": "GLIDE", "VQDM": "VQDM", "SD 1.5": "SD 1.5", "Wukong": "Wukong", "Midjourney": "Midjourney"}
assert set(sub.generator) == set(NAMES), sorted(set(sub.generator))      # pvd.images already uses these names
CLASSES = ["real"] + list(NAMES.values())
display(sub.cls.value_counts().reindex(CLASSES).rename("images").to_frame())
print("feature matrix:", X_eq.shape)

# %% [markdown]
# **What it looks like.** Three images per class, drawn at random, after the same equalisation the probe sees (centre crop, 224 px, JPEG q96).
# Can you name the generator? A few leave a look you can see (some BigGAN images are warped); most do not, and the probe below has to find what the eye misses.

# %%
from PIL import Image

fig, axs = plt.subplots(3, len(CLASSES), figsize=(2.1 * len(CLASSES), 6.6))
for j, c in enumerate(CLASSES):
    for i, r in enumerate(sub[sub.cls == c].sample(3, random_state=7 if c == "real" else 1).itertuples()):   # real: a draw with no people (ethics rule)
        axs[i, j].imshow(I.equalise(np.asarray(Image.open(r.path).convert("RGB")))); axs[i, j].axis("off")
    axs[0, j].set_title(c, fontsize=10)
plt.suptitle("Tiny GenImage: real ImageNet photos and seven generators (equalised)", y=1.0); plt.tight_layout()
plt.savefig(OUT / "examples.png", dpi=90); plt.show()

# %% [markdown]
# ## 1 · Closed set: name the generator
#
# Logistic regression on the 768 CLIP numbers, 8 classes, 5-fold cross-validation (every image is predicted by a model that did not see it).
# Chance is 1 in 8 = 12.5% if the classes were balanced; here `real` has 3,500 images and each generator 500, so "always say real" scores 50%. We report balanced accuracy (the mean of the per-class recalls) for that reason.

# %%
def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))

cv = StratifiedKFold(5, shuffle=True, random_state=0)
y = sub.cls.values
P_eq = cross_val_predict(probe(), X_eq, y, cv=cv, method="predict_proba")
lab_order = np.array(sorted(set(y)))
pred_eq = lab_order[P_eq.argmax(1)]

def bal_acc(yt, yp):
    return float(np.mean([(yp[yt == c] == c).mean() for c in np.unique(yt)]))

cm = confusion_matrix(y, pred_eq, labels=CLASSES, normalize="true")
fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 0.5 else "black")
ax.set(xticks=range(len(CLASSES)), xticklabels=CLASSES, yticks=range(len(CLASSES)), yticklabels=CLASSES,
       xlabel="predicted", ylabel="true", title=f"Which generator? CLIP probe, equalised images (balanced accuracy {bal_acc(y, pred_eq):.1%})")
plt.setp(ax.get_xticklabels(), rotation=35, ha="right"); plt.colorbar(im, fraction=0.04)
plt.tight_layout(); plt.savefig(OUT / "confusion.png", dpi=120); plt.show()
per_class = pd.Series({c: float((pred_eq[y == c] == c).mean()) for c in CLASSES}, name="recall")
display(per_class.round(3).to_frame())

# %% [markdown]
# ## 2 · How much was the file format?
#
# The same probe on CLIP features of the **raw** files (original PNG or JPEG, original size). If attribution is much easier on raw files, part of the "fingerprint" is the file, not the image.

# %%
P_raw = cross_val_predict(probe(), X_raw, y, cv=cv, method="predict_proba")
pred_raw = lab_order[P_raw.argmax(1)]
fmt = pd.DataFrame({"raw files": [bal_acc(y, pred_raw)] + [float((pred_raw[y == c] == c).mean()) for c in CLASSES],
                    "equalised": [bal_acc(y, pred_eq)] + [float((pred_eq[y == c] == c).mean()) for c in CLASSES]},
                   index=["balanced accuracy"] + CLASSES)
display(fmt.round(3))

# %% [markdown]
# ## 3 · Open set: the generator nobody has seen
#
# Leave one generator out of training entirely (train on real + 6 generators), then show the classifier the held-out generator's images.
# Two questions:
# * **Where does it put them?** A closed-set classifier must pick one of its 7 known classes.
# * **Can it say "unknown"?** The simplest rule: if the highest class probability is below a threshold, answer "unknown". The threshold is set so that 95% of *known* test images (from a 20% split of the 6 known generators and real) keep their answer.
#
# A rule that flags the unseen generator as "unknown" far more often than 5% has noticed something new.

# %%
from sklearn.model_selection import train_test_split

rows, where = [], {}
for g in NAMES.values():
    known = sub.cls != g
    idx_tr, idx_val = train_test_split(np.flatnonzero(known), test_size=0.2, stratify=y[known], random_state=0)
    m = probe().fit(X_eq[idx_tr], y[idx_tr])
    conf_val = m.predict_proba(X_eq[idx_val]).max(1)
    thr = np.quantile(conf_val, 0.05)                             # 95% of known images stay above
    P_h = m.predict_proba(X_eq[~known.values])
    pred_h = m.classes_[P_h.argmax(1)]
    rows.append({"held-out generator": g, "flagged unknown": float((P_h.max(1) < thr).mean()), "known flagged unknown": 0.05,
                 "called real": float((pred_h == "real").mean()), "called a fake generator": float((pred_h != "real").mean()),
                 "most common wrong name": pd.Series(pred_h).value_counts().index[0]})
    where[g] = pd.Series(pred_h).value_counts(normalize=True)
openset = pd.DataFrame(rows).set_index("held-out generator")
display(openset.round(3))

fig, ax = plt.subplots(figsize=(10, 4))
W_ = pd.DataFrame(where).T.fillna(0)[[c for c in CLASSES if c in pd.DataFrame(where).T.columns]]
W_.plot.barh(stacked=True, ax=ax, colormap="tab10", width=0.8)
ax.set(xlabel="share of the held-out generator's images", title="Where does a closed-set classifier put a generator it never saw?")
ax.legend(fontsize=7, ncol=4, loc="lower right"); plt.tight_layout(); plt.savefig(OUT / "openset.png", dpi=120); plt.show()

# %% [markdown]
# ## 4 · Same generators, different files
#
# Unbiased Tiny GenImage holds images from the same 7 generators, every one saved as JPEG by the dataset authors (images 01). Train on all of Tiny (equalised), predict the generator of the Unbiased images (equalised the same way). Real photos excluded: the question is only "which generator".

# %%
unb = I.unbiased_rows()
sub_u = pd.concat([d.sample(min(len(d), N_PER), random_state=0) for _, d in unb.groupby("generator")]).reset_index(drop=True)
X_u = I.cached_clip(f"unbiased_equal_{N_PER}", sub_u.path.tolist(), transform=I.equalise)
assert len(X_u) == len(sub_u)
sub_u["cls"] = np.where(sub_u.label == 1, sub_u.generator.map(lambda c: NAMES.get(c, c)), "real")
fk = (sub_u.cls != "real").values
m_all = probe().fit(X_eq[sub.cls != "real"], y[sub.cls != "real"])
pred_u = m_all.predict(X_u[fk])
yu = sub_u.cls.values[fk]
transfer = pd.Series({c: float((pred_u[yu == c] == c).mean()) for c in NAMES.values() if (yu == c).any()}, name="recall on Unbiased")
print(f"generator attribution, Tiny -> Unbiased (fakes only, 7 classes): balanced accuracy {bal_acc(yu, pred_u):.1%} (chance 14.3%)")
display(transfer.round(3).to_frame())

# %% [markdown]
# ## 5 · Lessons
#
# Written from this run (7 generators × 500 images + 3,500 real; one 5-fold split). The cell below prints this run's numbers.
#
# 1. **Attribution works for architectures, less for products.** Balanced accuracy 76.3% over 8 classes (chance 12.5%). BigGAN 93%, ADM 91%, GLIDE 86% are easy to name.
#    SD 1.5 (54%) and Wukong (56%) are the hard pair: each is called the other 19% of the time. Wukong is a fine-tuned Stable Diffusion with the same image decoder, so CLIP sees "a Stable Diffusion image" and cannot tell which one. Midjourney is right 70% of the time and called *real* 16%.
# 2. **Part of the fingerprint is the file.** On the raw files (their own format and size) the same probe reaches 82.0%, six points more than after equalising; SD 1.5 and VQDM gain most. An attribution claim on raw benchmark files partly names the dataset's file pipeline.
# 3. **A closed-set classifier does not notice a new generator.** Held out of training, a generator is flagged "unknown" by the max-probability rule in only 7-19% of its images, against 5% of known images (the rule's set false-alarm rate). Midjourney, the most photographic, is flagged in 6.6% and called *real* in 43%.
#    The rest get a confident wrong name: an unseen GAN or pixel-diffusion model is mostly called VQDM, an unseen SD 1.5 is called Wukong and vice versa.
# 4. **Known generators survive the re-save.** Trained on Tiny, the 7-class probe names the generator of the Unbiased JPEG copies with 82.9% balanced accuracy (fakes only, chance 14.3%); SD 1.5 (65%) and Wukong (70%) are again the weakest.
#
# **So:** "this image was made by X" is trustworthy only among the generators in the training list, and the list is always out of date. A useful attribution system needs an explicit "none of these" answer that is tested on held-out generators; the plain confidence threshold here barely does better than chance at that.
# **Not measured here:** better open-set rules (distance to class means, energy scores), and generators released after GenImage (2023).

# %%
print(f"closed set, equalised: balanced accuracy {bal_acc(y, pred_eq):.3f}; raw files {bal_acc(y, pred_raw):.3f}")
print(fmt.round(3).to_string())
print(openset.round(3).to_string())
print(f"Tiny -> Unbiased: {bal_acc(yu, pred_u):.3f}")
print(transfer.round(3).to_string())
