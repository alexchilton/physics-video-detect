# %% [markdown]
# # DFDC 05 · Does a deepfake have a pulse?
#
# **The claim.** Your skin turns very slightly darker in green with every heartbeat: more blood under the skin absorbs more green light.
# A camera sees this as a colour flicker of a fraction of a grey level, and **remote photoplethysmography (rPPG)** recovers your heart rate from it.
# Several papers (FakeCatcher, Ciftci et al. 2020; DeepRhythm, Qi et al. 2020) argue that a face swap breaks this signal, so "no pulse" means "fake".
#
# **The question of this notebook.** Before we ask "does the fake have a pulse?", we must ask "does the *real* video still have one?".
# If compression already removed the pulse from the real videos, "no pulse" cannot separate real from fake.
#
# | section | question |
# |---|---|
# | 0 | How does rPPG work? (diagram, the algorithm in 20 lines) |
# | 1 | A toy: a synthetic face trace with a known 72 bpm pulse |
# | 2 | Positive control: write a known pulse into real videos. How small a pulse can we still find? |
# | 3 | Real vs fake on FaceForensics++: is there a pulse in either? |
# | 4 | Does H.264 compression kill a pulse that is there? |
# | 5 | Lessons |
#
# **Data rules.** FaceForensics++ shows real people (YouTube presenters). No face is displayed in this notebook; only colour traces, spectra and numbers.

# %%
import os
import tempfile
from pathlib import Path

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_TARGETS = 12 if QUICK else 100      # FF++ target videos for section 3 (each: 1 original + 5 fakes)
N_INJECT = 4 if QUICK else 20         # real videos for the positive controls (sections 2 and 4)
N_FRAMES = 300                        # 12 s at 25 fps
N_JOBS = 4                            # CPU workers (the face detector runs on CPU)
N_BOOT = 300 if QUICK else 2000
BPM = 72.0                            # the injected heart rate
TOL_BPM = 6.0                         # "found" = estimated heart rate within +-6 bpm of the injected one

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from joblib import Parallel, delayed

from pvd import config as C, dfdc as D, rppg as R, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "dfdc05"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = C.CACHE / "rppg"; CACHE.mkdir(parents=True, exist_ok=True)
CHANCE = 2 * TOL_BPM / (60 * (R.HR_BAND[1] - R.HR_BAND[0]))
print(f"chance of a random peak landing within +-{TOL_BPM:.0f} bpm of {BPM:.0f}: {CHANCE:.1%}")

# %% [markdown]
# ## 0 · How rPPG works
#
# 1. Find the face in every frame and take the inner skin region (cheeks, nose, lower forehead; no hair, eyes or background).
# 2. Average its red, green and blue values: one RGB triple per frame, a (frames × 3) **trace**.
# 3. **POS** (Wang et al. 2017, "Algorithmic principles of remote PPG"): in windows of 1.6 s, divide each colour by its mean, then project onto two directions orthogonal to the skin tone.
#    Brightness changes (a head turn, a lamp) move all three colours together and mostly cancel; the pulse moves green more than red and survives.
# 4. Band-pass 0.7–4 Hz (42–240 beats per minute) and take the power spectrum.
# 5. The heart rate is the peak. The **SNR** (de Haan & Jeanne 2013) is the power within ±6 bpm of the peak and its first harmonic, against all other power in the band, in dB.
#
# **The negative control we always carry:** the same computation on a **background patch** of the same size (a top corner, away from the face).
# A wall has no pulse. If the face's SNR is no higher than the wall's, we found nothing.

# %%
viz.pipeline_diagram([("video", "12 s, 25 fps"), ("face box", "YuNet, every frame"), ("skin mean", "RGB per frame"),
                      ("POS", "cancel brightness"), ("band-pass", "42-240 bpm"), ("spectrum", "peak = heart rate\nSNR = peak vs rest")],
                     title="rPPG: from pixels to a heart rate", width=2.3)
plt.savefig(OUT / "pipeline.png", dpi=120, bbox_inches="tight"); plt.show()

import inspect
print(inspect.getsource(R.pos))

# %% [markdown]
# ## 1 · A toy with a known answer
#
# We build a 12 s trace of a face by hand: a skin tone, a 72 bpm pulse of 0.3 grey levels (green 1.0×, red 0.4×, blue 0.2×),
# a slow brightness drift and a head-turn step of 4 grey levels (both affect all colours equally), and pixel noise of 0.3 grey levels per frame.
# The pulse is invisible in the raw trace: the drift and the step are more than ten times larger.

# %%
fps, T = 25.0, N_FRAMES
t = np.arange(T) / fps
rng = np.random.default_rng(0)
skin = np.array([180.0, 130.0, 110.0])
pulse = 0.3 * np.sin(2 * np.pi * BPM / 60 * t)
bright = 3 * np.sin(2 * np.pi * 0.05 * t) + 4 * (t > 6)                      # drift + a step at 6 s
toy = (skin[None] * (1 + bright[:, None] / 150)
       - pulse[:, None] * np.array([0.4, 1.0, 0.2])[None]
       + rng.normal(0, 0.3, (T, 3)))
h = R.pos(toy, fps)
hr = R.heart_rate(h, fps)
f, p = R.spectrum(R.bandpass(h, fps), fps)

fig, ax = plt.subplots(1, 3, figsize=(15, 3.4))
for c, col in enumerate("rgb"):
    ax[0].plot(t, toy[:, c] - toy[:, c].mean(), col, lw=0.8, label="RGB"[c])
ax[0].set(title="raw trace (mean removed)", xlabel="s", ylabel="grey levels"); ax[0].legend()
ax[1].plot(t, R.bandpass(h, fps), "k", lw=0.8); ax[1].set(title="POS + band-pass", xlabel="s")
ax[2].plot(60 * f, p, "k"); ax[2].axvline(BPM, color="tab:green", ls="--", label=f"true {BPM:.0f} bpm")
ax[2].set(xlim=(30, 250), title=f"spectrum: peak {hr['hr_bpm']:.1f} bpm, SNR {hr['snr_db']:.1f} dB", xlabel="beats per minute"); ax[2].legend()
plt.tight_layout(); plt.savefig(OUT / "toy.png", dpi=120); plt.show()

# without POS: green channel alone
hg = R.heart_rate(toy[:, 1] - toy[:, 1].mean(), fps)
print(f"POS: {hr['hr_bpm']:.1f} bpm (SNR {hr['snr_db']:.1f} dB) | green channel alone: {hg['hr_bpm']:.1f} bpm (SNR {hg['snr_db']:.1f} dB)")

# %% [markdown]
# ## 2 · Positive control: how small a pulse can we find in a real video?
#
# The toy is too kind: real faces move, the box jitters, and the video is compressed.
# So we take real FF++ originals (c23), **write a 72 bpm pulse into the face pixels** (green darkens by *a* grey levels, red by 0.4 *a*),
# save the result **losslessly** (H.264 CRF 0), and run the same rPPG.
# The written pulse sits on top of whatever natural pulse the video still has; a natural pulse near 72 bpm would make it look easier, so we also report the amplitude 0 row: how often 72 ± 6 bpm is "found" with nothing written.

# %%
def cached_traces(path: str, tag: str) -> dict | None:
    f = CACHE / f"{tag}.npz"
    if f.exists():
        z = np.load(f)
        return {k: (z[k] if z[k].ndim else float(z[k])) for k in z.files} if z.files else None
    tr = R.traces(path, N_FRAMES)
    np.savez(f, **(tr or {}))
    return tr


def measure(tr: dict | None) -> dict:
    if tr is None:
        return {"hr_face": np.nan, "snr_face": np.nan, "hr_bg": np.nan, "snr_bg": np.nan, "face_px": np.nan}
    a, b = R.heart_rate(R.pos(tr["face"], tr["fps"]), tr["fps"]), R.heart_rate(R.pos(tr["bg"], tr["fps"]), tr["fps"])
    return {"hr_face": a["hr_bpm"], "snr_face": a["snr_db"], "hr_bg": b["hr_bpm"], "snr_bg": b["snr_db"], "face_px": tr["face_px"]}


def inject_measure(path: str, amp: float, crf: int) -> dict:
    tag = f"inject_{Path(path).stem}_a{amp:g}_crf{crf}"
    f = CACHE / f"{tag}.npz"
    if not f.exists():
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "v.mp4"
            R.inject_and_encode(path, out, amp, crf, N_FRAMES, BPM)
            tr = R.traces(out, N_FRAMES)
        np.savez(f, **(tr or {}))
    return {"video": Path(path).stem, "amp": amp, "crf": crf, **measure(cached_traces(None, tag))}


ff = D.ffpp_rows("c23", N_TARGETS)
originals = ff[ff.method == "original"].path.tolist()
inject_videos = originals[:N_INJECT]
AMPS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
jobs = [(v, a, 0) for v in inject_videos for a in AMPS]
sens = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(inject_measure)(*j) for j in jobs))
sens["found"] = (sens.hr_face - BPM).abs() <= TOL_BPM
tab = sens.groupby("amp").agg(videos=("found", "size"), found=("found", "sum"), median_snr_db=("snr_face", "median"))
tab["found_rate"] = tab.found / tab.videos
display(tab.round(2))

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(tab.index, tab.found_rate, "o-k")
ax.axhline(CHANCE, color="grey", ls=":", label=f"chance ({CHANCE:.0%})")
ax.set(xscale="symlog", xlabel="written pulse amplitude (grey levels, green)", ylabel="videos where 72 bpm is found",
       title="Sensitivity on real videos, lossless", ylim=(-0.05, 1.05)); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "sensitivity.png", dpi=120); plt.show()

# %% [markdown]
# Reading the curve: the amplitude where the curve rises is the **floor** of this pipeline on these videos.
# A natural pulse weaker than that floor is invisible to us, whether the video is real or fake.
#
# The amplitude 0 row (nothing written) is not at the 6% "chance" line: spectral peaks of these videos bunch in 50–110 bpm even on the background (section 3), so a peak lands near 72 bpm more often than a uniform guess.
# The useful baseline is therefore the amplitude 0 row itself (15% in the full run, 3 of 20 videos).

# %% [markdown]
# ## 3 · Real vs fake: is there a pulse in either?
#
# Each FF++ fake shares background, camera and lighting with its target original, so we compare **pairs**: the original and its five fakes.
# With no ground-truth heart rate, the test of "is there a pulse at all" is the background control: **face SNR minus background SNR**.
# A face with a pulse should beat its wall; a face without one should not.
# Second test: does the face SNR separate originals from fakes (AUC, higher SNR = real; CI by bootstrap over target videos)?

# %%
def row_measure(r) -> dict:
    return {"name": r["name"], "method": r["method"], "target": r["target"], "label": r["label"], **measure(cached_traces(r["path"], r["name"]))}

res = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(row_measure)(r) for r in ff.to_dict("records")))
res["face_minus_bg_db"] = res.snr_face - res.snr_bg
res["hr_plausible"] = res.hr_face.between(50, 110)
res["bg_hr_plausible"] = res.hr_bg.between(50, 110)
print(f"{res.snr_face.notna().sum()} of {len(res)} videos traced (others: no face in enough frames)")
summary = res.groupby("method").agg(videos=("snr_face", "count"), face_snr_db=("snr_face", "median"), bg_snr_db=("snr_bg", "median"),
                                    face_minus_bg_db=("face_minus_bg_db", "median"),
                                    face_beats_bg=("face_minus_bg_db", lambda s: (s > 0).mean()),
                                    hr_in_50_110=("hr_plausible", "mean"), bg_hr_in_50_110=("bg_hr_plausible", "mean"))
order = ["original"] + list(D.FFPP_METHODS)
summary = summary.loc[order]
display(summary.round(2))

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
data = [res.loc[res.method == m, "face_minus_bg_db"].dropna() for m in order]
ax[0].boxplot(data, tick_labels=order, showfliers=False); ax[0].axhline(0, color="grey", ls=":")
ax[0].set(ylabel="face SNR - background SNR (dB)", title="Does the face beat the wall? (0 = no pulse found)")
ax[0].tick_params(axis="x", rotation=25)
bins = np.arange(40, 245, 10)
ax[1].hist(res.loc[res.method == "original", "hr_face"], bins, alpha=0.6, label="original: face", density=True)
ax[1].hist(res.loc[res.method == "original", "hr_bg"], bins, alpha=0.6, label="original: background", density=True)
ax[1].axvspan(50, 110, color="tab:green", alpha=0.08, label="typical resting heart rate")
ax[1].set(xlabel="estimated heart rate (bpm)", title="Real faces: where does the spectral peak land?"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT / "real_vs_fake.png", dpi=120); plt.show()

# %%
rows = []
for m in D.FFPP_METHODS:
    d = res[res.method.isin(["original", m])].dropna(subset=["snr_face"])
    y = (d.method == m).astype(int).values
    a, lo, hi = ST.bootstrap_ci(ST.auc, y, -d.snr_face.values, d.target.values, n_boot=N_BOOT)
    rows.append({"method": m, "AUC (low face SNR = fake)": a, "lo": lo, "hi": hi, "pairs": d.target.nunique()})
auc_tab = pd.DataFrame(rows).set_index("method")
display(auc_tab.round(3))

# %% [markdown]
# ## 4 · Does compression kill a pulse that is there?
#
# FF++ c23 is H.264 at about CRF 23 (what platforms serve). Maybe the pipeline is fine and compression wiped the pulse.
# We write a 0.5 grey-level pulse (above the floor from section 2) into real videos and encode at a ladder of CRF values (0 = lossless, 51 = worst).

# %%
CRFS = [0, 18, 23, 30, 35, 40]
jobs = [(v, 0.5, c) for v in inject_videos for c in CRFS]
lad = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(inject_measure)(*j) for j in jobs))
lad["found"] = (lad.hr_face - BPM).abs() <= TOL_BPM
lt = lad.groupby("crf").agg(videos=("found", "size"), found=("found", "sum"), median_snr_db=("snr_face", "median"))
lt["found_rate"] = lt.found / lt.videos
display(lt.round(2))

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(lt.index, lt.found_rate, "o-k"); ax.axhline(CHANCE, color="grey", ls=":", label=f"chance ({CHANCE:.0%})")
ax.axvline(23, color="tab:blue", ls="--", alpha=0.5, label="FF++ c23")
ax.set(xlabel="H.264 CRF (higher = more compression)", ylabel="videos where 72 bpm is found", ylim=(-0.05, 1.05),
       title="A 0.5 grey-level pulse under compression"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "crf_ladder.png", dpi=120); plt.show()

# %% [markdown]
# ## 5 · Lessons
#
# Written from the full run (`PVD_QUICK=0`: 100 FF++ targets, 600 videos; 20 videos for each injection row). The cell below prints this run's numbers.
#
# 1. **rPPG works when the pulse is there.** The toy's 72 bpm comes back as 71.4 bpm through a brightness step ten times larger than the pulse.
#    Written into real faces and saved losslessly, a pulse of 1.0 grey level is found in 20 of 20 videos, 0.5 in 15 of 20, 0.3 in 9 of 20, and 0.2 or less no more often than with nothing written (2–3 of 20).
# 2. **Real FF++ videos show no pulse to this pipeline.** The real face's SNR (median −4.3 dB) is no better than the wall behind it (−4.5 dB); the face beats the wall in 45% of real videos, a coin toss.
#    The heart rates "found" on real faces sit in 50–110 bpm in 76% of videos, but so do 79% of the background "heart rates": the plausible range is a property of the spectrum of these videos, not a heartbeat.
# 3. **So "no pulse" cannot separate real from fake here.** Face SNR as a fake score gives AUC 0.47–0.50 for Face2Face, FaceSwap, NeuralTextures and FaceShifter (all CIs include 0.5).
#    For Deepfakes it is 0.405 (0.33–0.48): the fakes have *more* periodic colour change in the heart-rate band than the originals, the opposite of the claim. HYPOTHESIS: the per-frame autoencoder swap flickers; I have not checked its spectrum.
# 4. **Compression is not what removed it.** A 0.5 grey-level pulse is still found at CRF 18 and 23 (17 of 20 each; FF++ c23 is about CRF 23) and dies gradually: 12, 8 and 4 of 20 at CRF 30, 35, 40.
#    The natural pulse in these videos must therefore be weaker than about 0.3 grey levels already in the source (small faces, YouTube's own earlier compression, lighting); I have not measured which.
# 5. **What a pulse detector needs.** Papers that report high accuracy with rPPG use features learned on top of these traces, often on the same dataset they test on. Our measurement says the plain physiological signal is below the noise in FF++ c23; whatever such a model learns there is something else (for Deepfakes, perhaps the flicker above).
#
# **Not measured here:** raw (uncompressed) FF++, which may keep the pulse; the CHROM and Green methods; larger face crops; Celeb-DF and DFDC.

# %%
o = summary.loc["original"]
print("pipeline floor (lossless), found rate by amplitude:", tab.found_rate.round(2).to_dict())
print(f"real FF++ c23 faces: median face SNR {o.face_snr_db:.1f} dB vs background {o.bg_snr_db:.1f} dB; face beats wall in {o.face_beats_bg:.0%}")
print(f"real faces with a peak in 50-110 bpm: {o.hr_in_50_110:.0%}; their backgrounds: {o.bg_hr_in_50_110:.0%} (a uniform peak in 42-240 bpm would give {60 / 198:.0%})")
print("AUC per method (low face SNR = fake):", auc_tab.iloc[:, 0].round(3).to_dict())
print("0.5 grey pulse found rate by CRF:", lt.found_rate.round(2).to_dict())
