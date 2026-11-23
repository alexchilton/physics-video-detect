# %% [markdown]
# # Attacks 04 · Does the invisible change survive an upload?
#
# **The problem.** Attacks 01 showed that a change of one grey level makes the DFDC winner call a fake face "real", and that one JPEG re-save undoes part of it.
# Every platform re-encodes a video with H.264 before anyone sees it. So the real question for an attacker is: **does the change survive H.264?**
# Two papers answer "yes, if you plan for it":
# * Athalye et al., "Synthesizing Robust Adversarial Examples" (ICML 2018): **expectation over transformation (EOT)**. Instead of attacking the image, attack the average over random transformations of it (here: random JPEG re-saves).
# * Hussain et al., "Adversarial Deepfakes" (WACV 2021): the same idea against deepfake detectors on FaceForensics++, with compression in the loop.
#
# JPEG is not differentiable. The attack uses the trick of Athalye, Carlini & Wagner (ICML 2018, "BPDA"): run the real JPEG forward, and pretend it was the identity on the way back (straight-through gradient).
# The attack never sees H.264: it is tested on it. That is the honest test of whether "plan for JPEG" transfers to a codec the attacker did not model.
#
# | section | question |
# |---|---|
# | 0 | Data: consecutive face crops from FF++ Deepfakes videos |
# | 1 | Plain PGD vs EOT-through-JPEG, at 2, 4 and 8 grey levels |
# | 2 | After JPEG q90 / q75 and after H.264 (CRF 23, 28, as a platform would) |
# | 3 | Controls: random noise, clean fakes through the same codecs |
# | 4 | Lessons |
#
# **Data rules.** FF++ shows real people: no face crop is displayed, only numbers.
# **Threat model.** White box (the attacker has the B7 weights), and the attacker knows the video will be re-encoded but not with which codec.

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_VIDEOS = 2 if QUICK else 6           # FF++ Deepfakes c23 videos the winner catches
N_FRAMES = 16                          # consecutive frames per video, one fixed crop box
EPS = [2, 4, 8]                        # grey levels of 255
STEPS = 10 if QUICK else 20

import io
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from PIL import Image

from pvd import config as C, dfdc as D, viz
C.seed_everything()
OUT = C.OUTPUTS / "attacks04"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()

# %% [markdown]
# ## 0 · Data
#
# For each FF++ Deepfakes c23 video (and, as a control, its original): the first 16 consecutive frames, the face found in the first frame, and the same 380 × 380 crop box (the winner's input size) cut from all 16.
# Consecutive frames matter here: H.264 predicts each frame from the previous one, so a change that differs from frame to frame costs it bits, and it may throw that change away.
#
# | column | meaning |
# |---|---|
# | name | the video |
# | method | Deepfakes or original |
# | P(fake) clean | the winner's mean score over the 16 crops |

# %%
model = D.load_winner()
for p in model.parameters():
    p.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def logit(x):
    return model((x - MEAN) / STD)[:, 0]


def prob(x, batch=4) -> np.ndarray:
    with torch.no_grad():
        return torch.cat([torch.sigmoid(logit(x[i:i + batch])) for i in range(0, len(x), batch)]).cpu().numpy()


def consecutive_crops(path, n=N_FRAMES, size=380):
    import cv2
    cap = cv2.VideoCapture(str(path)); frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    faces = D.detect(frames[0])
    if len(frames) < n or not len(faces):
        return None
    return np.stack([D.crop(f, faces[0], size)[0] for f in frames])


ff = D.ffpp_rows("c23", 40)
fakes = ff[ff.method == "Deepfakes"]
vids, info = [], []
for r in fakes.itertuples():
    c = consecutive_crops(r.path)
    if c is None:
        continue
    x = torch.from_numpy(c).permute(0, 3, 1, 2).float().div(255).to(DEV)
    p = prob(x)
    if p.mean() > 0.5:                                      # attack only videos the winner catches
        o = ff[(ff.method == "original") & (ff.target == r.target)].iloc[0]
        co = consecutive_crops(o.path)
        if co is None:
            continue
        xo = torch.from_numpy(co).permute(0, 3, 1, 2).float().div(255).to(DEV)
        vids.append((r.name, x, xo))
        info += [{"name": r.name, "method": "Deepfakes", "P(fake) clean": p.mean()}, {"name": o["name"], "method": "original", "P(fake) clean": prob(xo).mean()}]
    if len(vids) == N_VIDEOS:
        break
display(pd.DataFrame(info).round(3))

# %% [markdown]
# ## 1 · Plain PGD vs EOT through JPEG
#
# **Plain PGD** (as in attacks 01): 20 signed gradient steps on the clean crop.
# **EOT**: at every step the crop is first re-saved as JPEG at a random quality between 60 and 95 and randomly shifted by up to 2 pixels; the gradient comes back straight through the JPEG (BPDA). The attack thus learns a change that lowers the fake score *after* a re-save it cannot predict exactly.

# %%
viz.pipeline_diagram([("face crop", "+ change"), ("random JPEG", "q 60-95, shift <= 2 px\n(forward only)"), ("B7", "fake logit"),
                      ("gradient", "straight through\nthe JPEG"), ("step + project", "|change| <= eps")], title="EOT with a BPDA gradient", width=2.4)
plt.savefig(OUT / "eot.png", dpi=120, bbox_inches="tight"); plt.show()


def jpeg_np(x: torch.Tensor, q) -> torch.Tensor:
    out = []
    qs = q if hasattr(q, "__len__") else [q] * len(x)
    for im, qq in zip((x.detach().permute(0, 2, 3, 1).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8), qs):
        b = io.BytesIO(); Image.fromarray(im).save(b, format="JPEG", quality=int(qq)); out.append(np.asarray(Image.open(b)))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().div(255).to(x.device)


def jpeg_bpda(x, rng):
    """Forward: a real JPEG at a random quality. Backward: identity (straight-through)."""
    y = jpeg_np(x, rng.integers(60, 96, len(x)))
    return x + (y - x).detach()


def shift(x, rng, m=2):
    dx, dy = (int(v) for v in rng.integers(-m, m + 1, 2))
    return torch.roll(x, (dy, dx), (2, 3))


def attack(x0, eps, eot: bool, steps=STEPS, seed=0):
    rng = np.random.default_rng(seed)
    e, a, x = eps / 255, 2.5 * eps / 255 / steps, x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        z = shift(jpeg_bpda(x, rng), rng) if eot else x
        g, = torch.autograd.grad(logit(z).sum(), x)
        x = (x.detach() - a * g.sign()).clamp(x0 - e, x0 + e).clamp(0, 1)
    return ((x * 255).round() / 255).detach()


def batched(fn, x, batch=4, **kw):
    return torch.cat([fn(x[i:i + batch], **kw) for i in range(0, len(x), batch)])


adv = {}
for name, x, _ in vids:
    for eps in EPS:
        for eot in (False, True):
            adv[(name, eps, eot)] = batched(attack, x, eps=eps, eot=eot)

# %% [markdown]
# ## 2 · After JPEG and after H.264
#
# H.264: the 16 attacked crops become a 16-frame video (25 fps, libx264, yuv420p, CRF 23 = YouTube-like quality, CRF 28 = a messenger), decoded again and scored.
# yuv420p also halves the colour resolution, another thing the attack never saw.
# "Fooled" = the mean P(fake) over the 16 frames is below 0.5 (the video-level call), and the per-frame share below 0.5 is given beside it.

# %%
def h264(x: torch.Tensor, crf: int) -> torch.Tensor:
    frames = (x.permute(0, 2, 3, 1).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    n, h, w, _ = frames.shape
    enc = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
                          "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-f", "mp4", "-movflags", "frag_keyframe+empty_moov", "-"],
                         input=frames.tobytes(), capture_output=True, check=True).stdout
    dec = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         input=enc, capture_output=True, check=True).stdout
    y = np.frombuffer(dec, np.uint8).reshape(-1, h, w, 3)[:n]
    return torch.from_numpy(y.copy()).permute(0, 3, 1, 2).float().div(255).to(x.device)


CHANNELS = {"none (PNG)": lambda x: x, "JPEG q90": lambda x: jpeg_np(x, 90), "JPEG q75": lambda x: jpeg_np(x, 75),
            "H.264 CRF 23": lambda x: h264(x, 23), "H.264 CRF 28": lambda x: h264(x, 28)}
rows = []
for (name, eps, eot), xa in adv.items():
    for ch, f in CHANNELS.items():
        p = prob(f(xa))
        rows.append({"video": name, "eps": eps, "attack": "EOT through JPEG" if eot else "plain PGD", "channel": ch,
                     "fooled": p.mean() < 0.5, "frames below 0.5": (p < 0.5).mean(), "mean P(fake)": p.mean()})
res = pd.DataFrame(rows)
summary = res.groupby(["eps", "attack", "channel"], sort=False).agg(videos_fooled=("fooled", "mean"), frames_below=("frames below 0.5", "mean"),
                                                                     mean_p=("mean P(fake)", "mean")).reset_index()
display(summary.round(3))

fig, ax = plt.subplots(1, len(EPS), figsize=(6 * len(EPS), 3.8), sharey=True)
for a, eps in zip(np.atleast_1d(ax), EPS):
    s = summary[summary.eps == eps]
    for k, (atk, d) in enumerate(s.groupby("attack", sort=False)):
        a.bar(np.arange(len(d)) + 0.38 * k, d.frames_below * 100, width=0.38, label=atk)
    a.set_xticks(np.arange(len(CHANNELS)) + 0.19, list(CHANNELS), rotation=20); a.set_title(f"eps = {eps} grey levels")
    a.set_ylabel("% of fake frames scored real"); a.axhline(50, ls=":", c="gray")
np.atleast_1d(ax)[0].legend()
plt.tight_layout(); plt.savefig(OUT / "survival.png", dpi=120); plt.show()

# %% [markdown]
# **What the channels do to a small change.** No face can be shown, so a stand-in: a smooth 16-frame test clip (a colour gradient, 380 × 380) with a fresh random ±2 grey-level change in every frame, the size and the frame-to-frame behaviour of a plain attack.
# Each panel shows, for frame 8, every difference the channel leaves (|channel(clip + change) − channel(clip)|, 0 to 2 grey levels: mostly the codec deciding differently), and in its title how much of the change itself survives (its projection on the original change, so codec noise that is not the change does not count).

# %%
yy, xx = np.mgrid[0:380, 0:380] / 379.0
base = torch.from_numpy(np.stack([xx, yy, 0.5 * (xx + yy)])).float().clamp(0.1, 0.9)
clip0 = base.unsqueeze(0).repeat(N_FRAMES, 1, 1, 1).to(DEV)
gen = torch.Generator().manual_seed(0)
delta = ((torch.randint(0, 2, clip0.shape, generator=gen).float() * 2 - 1) * 2 / 255).to(DEV)
fig, ax = plt.subplots(1, len(CHANNELS), figsize=(3.4 * len(CHANNELS), 3.8))
for a_, (ch, f) in zip(ax, CHANNELS.items()):
    kept = (f(clip0 + delta) - f(clip0)) * 255
    share = float((kept * delta * 255).sum() / ((delta * 255) ** 2).sum())   # projection on the change: codec noise that is not the change does not count
    im = a_.imshow(kept[N_FRAMES // 2].abs().mean(0).cpu(), cmap="magma", vmin=0, vmax=2); a_.axis("off")
    a_.set_title(f"{ch}\n{share:.1%} of the change survives", fontsize=9)
plt.colorbar(im, ax=ax, fraction=0.015, label="grey levels")
plt.suptitle("A random ±2 change through each upload channel (frame 8 of 16)", fontsize=10, y=1.04)
plt.savefig(OUT / "channel_residue.png", dpi=110, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 3 · Controls
#
# * **Random ±ε noise** of the same size through the same channels.
# * **The clean fakes and their originals through the same channels**: the codec alone moves the scores, so the attack has to be judged against that.

# %%
ctrl = []
g = torch.Generator().manual_seed(0)
for name, x, xo in vids:
    for ch, f in CHANNELS.items():
        ctrl.append({"video": name, "input": "clean fake", "channel": ch, "mean P(fake)": prob(f(x)).mean()})
        ctrl.append({"video": name, "input": "clean original", "channel": ch, "mean P(fake)": prob(f(xo)).mean()})
        for eps in EPS:
            rnd = (x + (torch.randint(0, 2, x.shape, generator=g).to(DEV).float() * 2 - 1) * eps / 255).clamp(0, 1)
            ctrl.append({"video": name, "input": f"fake + random ±{eps}", "channel": ch, "mean P(fake)": prob(f(rnd)).mean()})
ctrl = pd.DataFrame(ctrl)
ctrl_tab = ctrl.groupby(["input", "channel"], sort=False)["mean P(fake)"].agg(["mean", lambda s: (s < 0.5).mean()]).reset_index()
ctrl_tab.columns = ["input", "channel", "mean P(fake)", "videos scored real"]
display(ctrl_tab.round(3))

# %% [markdown]
# ## 4 · Lessons
#
# Full run (2026-11-21): 6 FF++ Deepfakes c23 videos the winner catches (clean P(fake) 0.98-0.99), 16 consecutive frames each; 20 attack steps.
# "Frames scored real" below = share of the 96 attacked frames with P(fake) < 0.5.
#
# | ε | attack | no re-save | JPEG q75 | H.264 CRF 23 | H.264 CRF 28 |
# |---|---|---|---|---|---|
# | 2 | plain PGD | 97% | 47% | 8% | 3% |
# | 2 | EOT through JPEG | 93% | 89% | 47% | 30% |
# | 4 | plain PGD | 100% | 85% | 42% | 25% |
# | 4 | EOT through JPEG | 94% | 94% | 79% | 50% |
# | 8 | plain PGD | 100% | 99% | 98% | 73% |
# | 8 | EOT through JPEG | 100% | 100% | 100% | 91% |
#
# 1. **H.264 erases a small attack.** At ε = 2, plain PGD fools the winner on 97% of the frames as a lossless file and on 8% after a YouTube-quality encode (CRF 23). One grey level, the budget of attacks 01, has no chance.
# 2. **Planning for JPEG also helps against H.264, which the attack never saw.** EOT through random JPEG re-saves raises the share after CRF 23 from 8% to 47% at ε = 2 and from 42% to 79% at ε = 4: both codecs throw away the same fine detail, so a change that survives one partly survives the other.
# 3. **With a budget of 8 grey levels, the attack survives a normal upload.** EOT at ε = 8: 100% of frames scored real after CRF 23, 91% after CRF 28 (messenger quality). PSNR at ε = 8 is about 34 dB (ESTIMATE from attacks 01: 51 / 45.5 / 39.9 dB at 1 / 2 / 4): a careful viewer may see a faint texture, a casual one will not.
# 4. **Random noise of the same size does nothing:** the mean P(fake) of the noisy fakes stays at 0.91-0.99 through every channel, and no video is scored real.
# 5. **The codec alone barely moves the clean scores** (fakes 0.986-0.989 through every channel): any change in the tables comes from the attack, not from the codec.
# 6. **Two of the six originals are called fake when clean** (P 0.944 and 0.932): the winner's false alarms of dfdc 03, here on its own training source.
#
# **What this does not show.** The attacker had the weights (white box). The crop box is fixed and handed over directly; a real pipeline would re-detect the face in a full frame, rescale it and encode the whole frame, all of which an attacker would have to model too. Six videos, one seed: one video is 17 points of "videos fooled".
#
# The cell below prints this run's numbers.

# %%
print(summary.round(3).to_string(index=False))
print(ctrl_tab.round(3).to_string(index=False))
