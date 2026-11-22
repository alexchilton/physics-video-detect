# %% [markdown]
# # Images 03 · Synthbuster: nine generators, most of them newer, against two detectors trained on older ones
#
# **The situation.** Images 01 trained a detector (a linear probe on frozen CLIP features, the UnivFD recipe) on GenImage, whose generators date from 2019-2022.
# Since then: DALL·E 3, Midjourney v5, Adobe Firefly, Stable Diffusion XL. (Synthbuster also has GLIDE and SD 1.3/1.4, of the same age and family as GenImage's own GLIDE and SD 1.5.) Does a detector trained on the old ones catch the new ones?
#
# **The data.** Synthbuster (Q. Bammey, IEEE Open Journal of Signal Processing 2023, [Zenodo 10066460](https://zenodo.org/records/10066460), CC BY-NC-SA 4.0): 1,000 photorealistic images from each of 9 generators, prompted from descriptions of the RAISE-1k camera photos, with names of living people removed. No image was compressed or resampled.
# The matching real photos (RAISE-1k) need a registration form, so they are not used here. The real side is **held-out ImageNet photos from GenImage** (never used in training).
# That changes what can be measured: content differs between the real and fake sets, so an AUC here mixes "fake vs real" with "RAISE-like scene vs ImageNet photo". The main number is therefore the **detection rate at a fixed false-alarm rate**, set on the real photos alone.
#
# | section | question |
# |---|---|
# | 0 | The data |
# | 1 | Two detectors, trained on GenImage: the CLIP probe, and Wang et al.'s ResNet-50 (trained on ProGAN) |
# | 2 | Per generator: how many fakes are caught at 5% and 1% false alarms? |
# | 3 | Lessons |

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_SB = 200 if QUICK else 1000          # Synthbuster images per generator
N_REAL = 500 if QUICK else 2000        # held-out GenImage real photos
N_PER = 500                            # the training sample of images 01 (its cached features are reused)

import io
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from IPython.display import display
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import config as C, images as I, stats as ST
C.seed_everything()
OUT = C.OUTPUTS / "images03"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()
SB_ZIP = C.DATA / "synthbuster" / "synthbuster.zip"
FEAT = C.DATA / "synthbuster" / "features"; FEAT.mkdir(parents=True, exist_ok=True)
GENS = ["glide", "stable-diffusion-1-3", "stable-diffusion-1-4", "stable-diffusion-2", "stable-diffusion-xl", "dalle2", "dalle3", "midjourney-v5", "firefly"]

# %% [markdown]
# ## 0 · The data
#
# | set | what | used for |
# |---|---|---|
# | GenImage (Tiny) train sample | 500 real ImageNet photos and 500 fakes per generator, 7 generators (BigGAN ... Midjourney v4-era) | training the CLIP probe (as images 01) |
# | GenImage held-out reals | ImageNet photos not in the training sample | the real side; sets the threshold |
# | Synthbuster | 1,000 PNGs per generator, 9 generators, read straight from the zip | the test |
#
# Every image, real and fake, is **equalised** as in images 01 (centre crop, 224 px, JPEG q96), so file format and size cannot help either detector.

# %%
zf = zipfile.ZipFile(SB_ZIP)
sb = pd.DataFrame([{"member": n, "generator": n.split("/")[1]} for n in zf.namelist() if n.endswith(".png")])
sb = pd.concat([d.sort_values("member").head(N_SB) for _, d in sb.groupby("generator")]).reset_index(drop=True)
tiny = I.tiny_rows()
sub = pd.concat([d.sample(N_PER, random_state=0) for _, d in tiny.groupby(["generator", "label"])]).reset_index(drop=True)
held = tiny[(tiny.label == 0) & ~tiny.path.isin(sub.path)].drop_duplicates("path").sample(N_REAL, random_state=1).reset_index(drop=True)
print(f"Synthbuster: {len(sb)} images ({N_SB} per generator); GenImage training sample {len(sub)}; held-out reals {len(held)}")
print(sb.groupby("generator").size().to_string())

with zf.open(sb.member.iloc[0]) as f:
    im0 = Image.open(f); print("first file:", im0.format, im0.size, im0.mode)

fig, ax = plt.subplots(1, 9, figsize=(18, 2.4))
for a, g in zip(ax, GENS):
    with zf.open(sb[sb.generator == g].member.iloc[0]) as f:
        a.imshow(I.equalise(np.asarray(Image.open(f).convert("RGB")))); a.set_title(g, fontsize=8); a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "examples.png", dpi=100); plt.show()

# %% [markdown]
# ## 1 · Two detectors
#
# * **CLIP probe**: logistic regression on CLIP ViT-L/14 features of the equalised GenImage training sample (images 01, section 4 B), fitted once on all seven generators.
# * **Wang et al. 2020** (`blur_jpg_prob0.5`): a ResNet-50 trained on ProGAN images with blur and JPEG augmentation, the detector of attacks 02. Not retrained; it sees the same equalised 224 px images.

# %%
def sb_images(df):
    for m in df.member:
        with zf.open(m) as f:
            yield I.equalise(np.asarray(Image.open(f).convert("RGB")))


def cached(name, gen_images, n, fn, chunk=128):
    f = FEAT / f"{name}.npy"
    if f.exists():
        return np.load(f)
    out, buf = [], []
    for x in gen_images:
        buf.append(x)
        if len(buf) == chunk:
            out.append(fn(buf)); buf = []
    if buf:
        out.append(fn(buf))
    arr = np.concatenate(out); assert len(arr) == n
    np.save(f, arr)
    return arr


def held_images():
    for p in held.path:
        yield I.equalise(I.load_rgb(p))


W = torchvision.models.resnet50(num_classes=1)
W.load_state_dict(torch.load(C.ROOT / "data/weights/cnndetection/blur_jpg_prob0.5.pth", map_location="cpu", weights_only=True)["model"])
W = W.eval().to(DEV)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def wang_logits(imgs):
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255).to(DEV)
    with torch.inference_mode():
        return W((x - MEAN) / STD)[:, 0].float().cpu().numpy()


X_tr = I.cached_clip(f"tiny_equal_{N_PER}", sub.path.tolist(), transform=I.equalise)      # cached by images 01 with the same sample
assert len(X_tr) == len(sub), (len(X_tr), len(sub))
probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(X_tr, sub.label)
X_sb = cached(f"sb_clip_{N_SB}", sb_images(sb), len(sb), I.clip_features)
X_rh = cached(f"held_clip_{N_REAL}", held_images(), len(held), I.clip_features)
w_sb = cached(f"sb_wang_{N_SB}", sb_images(sb), len(sb), wang_logits)
w_rh = cached(f"held_wang_{N_REAL}", held_images(), len(held), wang_logits)
S = {"CLIP probe (GenImage)": (probe.predict_proba(X_sb)[:, 1], probe.predict_proba(X_rh)[:, 1]),
     "Wang ResNet-50 (ProGAN)": (w_sb, w_rh)}

# %% [markdown]
# ## 2 · Per generator: fakes caught at a fixed false-alarm rate
#
# The threshold is the score that 5% (or 1%) of the held-out real photos exceed. "Caught" = share of that generator's images above it.
# The AUC column is real-vs-generator; read it with the content caveat from the introduction.

# %%
rows = []
for det, (s_f, s_r) in S.items():
    t5, t1 = np.quantile(s_r, 0.95), np.quantile(s_r, 0.99)
    for g in GENS:
        k = (sb.generator == g).to_numpy()
        y = np.r_[np.zeros(len(s_r)), np.ones(k.sum())]
        rows.append({"detector": det, "generator": g, "caught at 5% FA": float((s_f[k] > t5).mean()), "caught at 1% FA": float((s_f[k] > t1).mean()),
                     "AUC": ST.auc(y, np.r_[s_r, s_f[k]])})
res = pd.DataFrame(rows)
display(res.pivot(index="generator", columns="detector", values="caught at 5% FA").loc[GENS].round(3))
display(res.round(3))

fig, ax = plt.subplots(figsize=(11, 3.6))
for k, (det, d) in enumerate(res.groupby("detector", sort=False)):
    d = d.set_index("generator").loc[GENS]
    ax.bar(np.arange(len(GENS)) + 0.4 * k, d["caught at 5% FA"], 0.4, label=det)
ax.set_xticks(np.arange(len(GENS)) + 0.2, GENS, rotation=20); ax.set_ylim(0, 1); ax.set_ylabel("share caught at 5% false alarms")
ax.legend(fontsize=8); ax.set_title("Synthbuster, equalised; threshold from held-out GenImage real photos")
plt.tight_layout(); plt.savefig(OUT / "caught.png", dpi=120); plt.show()

# %% [markdown]
# ## 2b · Control: real photos that are not ImageNet
#
# The threshold was set on ImageNet photos. If a detector flags anything that does not look like ImageNet, it would "catch" Synthbuster for the wrong reason.
# Test: a frame (at 1 s) from each of the 433 **real** video clips of the main project (Physics-IQ table-top scenes, dash cams, CCTV, vlogs), equalised the same way, scored at the same thresholds. A detector that knows real from fake should flag about 5% (and 1%) of them.

# %%
import subprocess

from pvd import data


def frame_at_1s(p):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", str(C.ROOT / p), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


vids = data.load_manifest(quick=False)
vids = vids[vids.label == "real"].reset_index(drop=True)
X_v = cached(f"video_real_clip_{len(vids)}", (I.equalise(frame_at_1s(p)) for p in vids.path), len(vids), I.clip_features)
w_v = cached(f"video_real_wang_{len(vids)}", (I.equalise(frame_at_1s(p)) for p in vids.path), len(vids), wang_logits)
rows = []
for det, s_v in [("CLIP probe (GenImage)", probe.predict_proba(X_v)[:, 1]), ("Wang ResNet-50 (ProGAN)", w_v)]:
    s_r = S[det][1]
    t5, t1 = np.quantile(s_r, 0.95), np.quantile(s_r, 0.99)
    for src, k in [("all real video frames", np.ones(len(vids), bool)), *[(f"  {g}", (vids.source == g).to_numpy()) for g in sorted(vids.source.unique())]]:
        rows.append({"detector": det, "real photos": src, "n": int(k.sum()), "flagged at 5% FA": float((s_v[k] > t5).mean()), "flagged at 1% FA": float((s_v[k] > t1).mean())})
ctrl = pd.DataFrame(rows)
display(ctrl.round(3))

# %% [markdown]
# ## 3 · Lessons
#
# Run 2026-11-22 (12 min on MPS for 11,000 images; the control adds 2 min). One sample per set, no bootstrap. The cell below prints the numbers.
#
# 1. **Taken at face value, the CLIP probe catches the new generators:** 64-95% of Synthbuster images at 5% false alarms (DALL·E 3 94.5%, DALL·E 2 63.8%), AUC 0.90-0.99.
# 2. **The control says not to take it at face value.** At the same threshold it flags **63.5% of real video frames** (Physics-IQ table tops 78.9%, vlogs 59.3%, dash cams 43.3%, CCTV 44.6%), where a working detector would flag 5%. HYPOTHESIS: the probe learned "fake vs ImageNet photo". The control frames differ from ImageNet in content *and* in codec (H.264), scaling and blur, so this control does not isolate the cause; a still-photo control from another source would. What it does show: the 5% threshold does not carry over to other real images, so the Synthbuster rates cannot be read as detection.
# 3. **Wang's ResNet-50 is the opposite: calibrated, but blind.** It flags 2.3% of real video frames at its 5% threshold (so the threshold carries over), and catches 0.2-15% of most generators. The exception is Stable Diffusion 2 at 40.6% (AUC 0.800). DALL·E 3 scores *below* the real photos (AUC 0.292). Caveat: equalising downscales Synthbuster's 1024 px images 4.6x and re-saves them as JPEG, which can remove the high-frequency trace this detector reads; a crop without resizing was not tested.
# 4. **So neither detector is usable here, for different reasons,** and only the control showed it. A per-generator detection rate needs real photos from the same source as the fakes: RAISE-1k for Synthbuster. RAISE needs a registration form, which is Alex's decision.
# 5. **The same lesson as images 01 and the main project, from the other side:** there the detector used a file property of the fakes; here it probably uses a property of the reals (content, codec or scale; not separated). A real/fake test is only as good as the match between its real and fake sets.

# %%
print(res.round(3).to_string(index=False))
print(ctrl.round(3).to_string(index=False))
