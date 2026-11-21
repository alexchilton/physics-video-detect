# %% [markdown]
# # Voice 04 · Audio laundering: does a phone line defeat the fake-voice detector?
#
# **The problem.** A fake voice reaches its victim through a channel: a phone call, a voice note, an MP3 on social media.
# Each channel throws away part of the signal. ASVspoof 2019 LA, the benchmark of notebooks 01-02, is clean 16 kHz audio.
# So the question for anyone deploying a detector: **what is its error rate after the channel it will actually hear?**
#
# | section | question |
# |---|---|
# | 0 | The data, the three detectors, the twelve channels |
# | 1 | What each channel does to the sound (one spectrogram per channel, and a distance number) |
# | 2 | Equal error rate of each detector after each channel, real and fake laundered alike |
# | 3 | The fixed threshold: false alarms and misses when the threshold was set on clean audio |
# | 4 | The attacker's move: pad only the fakes with silence |
# | 5 | Lessons |
#
# **Detectors** (all trained once on clean LA **train**, attacks A01-A06; tested on LA **eval**, unseen attacks A07-A19 and speakers):
#
# | detector | features | from |
# |---|---|---|
# | silence | leading silence only, one number per file (−40 dB rule) | voice 01, section 4 (EER 16.1% on the full clean eval) |
# | LFCC raw | mean and s.d. of 20 LFCCs over the whole file | voice 01, section 5 (the official baseline's features; EER 17.1%) |
# | LFCC trimmed | the same after cutting the silence off | voice 01, section 5 |
#
# Each is a logistic regression, so a score is P(spoof).

# %%
import os

QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_PER_CLASS = 100 if QUICK else 1000   # eval files per class (bona fide / spoof), spoofs spread over the 13 eval attacks
N_JOBS = 4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import audio as A, config as C, stats as ST, watermark as W
C.seed_everything()
OUT = C.OUTPUTS / "voice04"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = C.CACHE / "voice_launder"; CACHE.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0 · Data, detectors, channels
#
# | channel | what it imitates |
# |---|---|
# | none | the benchmark file |
# | mp3 64 / mp3 24 | a podcast or social-media upload / a low-quality one |
# | aac 32 | a video platform's audio track |
# | opus 24 / opus 12 | a WhatsApp-style voice note / a poor connection |
# | phone | a classic call: 8 kHz, G.711 µ-law |
# | lowpass 4k | a narrow-band headset |
# | noise 20 / noise 10 | a quiet room / a street, white noise at 20 / 10 dB SNR |
# | encodec 6 / encodec 1.5 | a neural codec (Meta EnCodec) at 6 / 1.5 kbps, as in voice 03 |

# %%
tr, tr_raw, tr_trim = A.features("train")
ev, _, _ = A.features("eval")
SIL = ["lead_s@-40"]
y_tr = tr.label.values


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))

DET = {"silence": lr().fit(tr[SIL].values, y_tr), "LFCC raw": lr().fit(tr_raw, y_tr), "LFCC trimmed": lr().fit(tr_trim, y_tr)}

bona = ev[ev.label == 0].sample(N_PER_CLASS, random_state=0)
spoof = pd.concat([g.sample(min(len(g), -(-N_PER_CLASS // ev[ev.label == 1].attack.nunique())), random_state=0)
                   for _, g in ev[ev.label == 1].groupby("attack")]).sample(N_PER_CLASS, random_state=0)
sample = pd.concat([bona, spoof]).reset_index(drop=True)
print(f"train {len(tr)} files; eval sample {len(sample)} ({(sample.label == 0).sum()} bona fide, {(sample.label == 1).sum()} spoof, "
      f"{sample[sample.label == 1].attack.nunique()} attacks)")
display(sample[["file", "speaker", "attack", "label"]].head(4) if "file" in sample else sample.head(4))

CHANNELS = {
    "none": lambda x, r: x,
    "mp3 64": lambda x, r: W.mp3(x, 64), "mp3 24": lambda x, r: W.mp3(x, 24),
    "aac 32": lambda x, r: W.aac(x, 32),
    "opus 24": lambda x, r: W.opus(x, 24), "opus 12": lambda x, r: W.opus(x, 12),
    "phone": lambda x, r: W.phone(x), "lowpass 4k": lambda x, r: W.lowpass(x, 4000),
    "noise 20": lambda x, r: W.noise(x, 20, r), "noise 10": lambda x, r: W.noise(x, 10, r),
    "encodec 6": lambda x, r: W.encodec(x, 6), "encodec 1.5": lambda x, r: W.encodec(x, 1.5),
}

# %% [markdown]
# ## 1 · What each channel does to the sound
#
# One bona fide file through every channel. The number is the log-mel spectral distance to the clean file (dB, lower = closer; it ignores phase, so a codec that keeps the sound but not the waveform scores low).

# %%
x0 = A.load(sample.path.iloc[0])
fig, axs = plt.subplots(3, 4, figsize=(16, 7.5), sharex=True, sharey=True)
for ax, (name, ch) in zip(axs.ravel(), CHANNELS.items()):
    y = ch(x0, np.random.default_rng(0))
    ax.imshow(W._log_mel(y), origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)
    ax.set_title(f"{name}: {W.mel_distance(x0, y):.1f} dB" if name != "none" else "none (clean)", fontsize=10)
for ax in axs[-1]:
    ax.set_xlabel("frame (10 ms)")
for ax in axs[:, 0]:
    ax.set_ylabel("mel band")
plt.suptitle("One utterance through twelve channels (log-mel spectrogram)", y=1.0); plt.tight_layout()
plt.savefig(OUT / "channels.png", dpi=110); plt.show()

# %% [markdown]
# ## 2 · Equal error rate after each channel
#
# Real and fake files go through the **same** channel (both reach the bank the same way). The detectors stay as trained on clean audio.
# Features are recomputed from the laundered audio and cached per file and channel.

# %%
def feats(path: str, channel: str, seed: int) -> np.ndarray:
    key = CACHE / channel.replace(" ", "_") / (os.path.basename(path).split(".")[0] + ".npy")
    if key.exists():
        return np.load(key)
    x = CHANNELS[channel](A.load(path), np.random.default_rng(seed))
    s = A.silence(x, -40.0)
    v = np.concatenate([[s["lead_s"], s["trail_s"], len(x) / A.SR], A.lfcc_stats(x), A.lfcc_stats(A.trim(x, -40.0))]).astype(np.float32)
    key.parent.mkdir(parents=True, exist_ok=True)
    np.save(key, v)
    return v


def scores(F: np.ndarray) -> dict:
    return {"silence": DET["silence"].predict_proba(F[:, :1])[:, 1], "LFCC raw": DET["LFCC raw"].predict_proba(F[:, 3:123])[:, 1],
            "LFCC trimmed": DET["LFCC trimmed"].predict_proba(F[:, 123:243])[:, 1]}

FEATS = {}
for ch in CHANNELS:
    jobs = 1 if ch.startswith("encodec") else N_JOBS          # the codec model is loaded per process; one process is enough
    FEATS[ch] = np.stack(Parallel(n_jobs=jobs)(delayed(feats)(p, ch, i) for i, p in enumerate(sample.path)))
    print(f"{ch}: done")

y = sample.label.values
rows = []
for ch, F in FEATS.items():
    for det, s in scores(F).items():
        rows.append({"channel": ch, "detector": det, "EER": A.eer(y, s), "AUC": ST.auc(y, s)})
res = pd.DataFrame(rows)
eer_tab = res.pivot(index="channel", columns="detector", values="EER").loc[list(CHANNELS)][list(DET)]
display(eer_tab.round(3))

# %%
fig, ax = plt.subplots(figsize=(11, 4))
xx = np.arange(len(CHANNELS))
for i, det in enumerate(DET):
    ax.bar(xx + (i - 1) * 0.27, eer_tab[det], 0.27, label=det)
ax.axhline(0.5, color="tab:red", ls=":", label="chance")
ax.set(xticks=xx, xticklabels=list(CHANNELS), ylabel="EER (lower = better)", title="Fake-voice detectors after the channel (trained on clean audio)")
ax.tick_params(axis="x", rotation=30); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT / "eer_by_channel.png", dpi=120); plt.show()

# %% [markdown]
# ## 3 · The fixed threshold
#
# A deployed detector has one threshold, set on the data it was validated on: here, each detector's EER threshold on **clean** eval audio.
# After a channel, how many real callers are flagged (false alarm rate) and how many fakes pass (miss rate)?

# %%
from sklearn.metrics import roc_curve

def eer_threshold(yv, s):
    fpr, tpr, th = roc_curve(yv, s)
    return th[np.nanargmin(np.abs(1 - tpr - fpr))]

TH = {det: eer_threshold(y, s) for det, s in scores(FEATS["none"]).items()}
rows = []
for ch, F in FEATS.items():
    for det, s in scores(F).items():
        rows.append({"channel": ch, "detector": det, "false alarms": float((s[y == 0] > TH[det]).mean()),
                     "misses": float((s[y == 1] <= TH[det]).mean())})
thr = pd.DataFrame(rows)
display(thr.pivot(index="channel", columns="detector", values=["false alarms", "misses"]).loc[list(CHANNELS)].round(3))

# %% [markdown]
# ## 4 · The attacker's move: pad only the fakes
#
# Notebook 01 showed that fakes start talking sooner. An attacker who has read it adds 0.5 s of quiet room noise (−60 dB re the speech) in front of every fake; real files stay as they are.

# %%
def pad_fake(path: str, label: int, seed: int) -> np.ndarray:
    key = CACHE / "pad_fakes" / (os.path.basename(path).split(".")[0] + ".npy")
    if key.exists():
        return np.load(key)
    x = A.load(path)
    if label == 1:
        rng = np.random.default_rng(seed)
        x = np.concatenate([rng.standard_normal(int(0.5 * A.SR)).astype(np.float32) * np.sqrt(np.mean(x ** 2)) * 1e-3, x])
    s = A.silence(x, -40.0)
    v = np.concatenate([[s["lead_s"], s["trail_s"], len(x) / A.SR], A.lfcc_stats(x), A.lfcc_stats(A.trim(x, -40.0))]).astype(np.float32)
    key.parent.mkdir(parents=True, exist_ok=True)
    np.save(key, v)
    return v

Fp = np.stack(Parallel(n_jobs=N_JOBS)(delayed(pad_fake)(p, l, i) for i, (p, l) in enumerate(zip(sample.path, sample.label))))
rows = []
for det, s in scores(Fp).items():
    s0 = scores(FEATS["none"])[det]
    rows.append({"detector": det, "EER clean": A.eer(y, s0), "EER fakes padded": A.eer(y, s), "AUC fakes padded": ST.auc(y, s),
                 "misses @ clean threshold": float((s[y == 1] <= TH[det]).mean())})
pad = pd.DataFrame(rows).set_index("detector")
display(pad.round(3))

# %% [markdown]
# ## 5 · Lessons
#
# Written from the full run (`PVD_QUICK=0`: 1,000 bona fide + 1,000 spoofed eval files, spoofs spread over the 13 unseen attacks; 12 channels). The cell below prints this run's numbers.
# On clean audio the three detectors reproduce voice 01 on this sample: silence 15.2%, LFCC raw 15.8%, LFCC trimmed 24.8% EER.
#
# 1. **Some channels destroy the LFCC detector completely.** After MP3 64 every one of the 2,000 files scores exactly 1.0 (EER 0.500: the scores are all tied, not shuffled); after a 4 kHz low-pass only 4 distinct scores remain. Phone (8 kHz µ-law) gives EER 0.546 and MP3 24 0.432. These channels cut the high frequencies, the LFCCs of those bands fall far outside anything seen in training (up to 14 standard deviations), and a linear model saturates.
# 2. **Other channels keep the ranking but break the threshold.** After Opus 12 (a voice note), EnCodec 6 or EnCodec 1.5, the EER barely moves (0.16-0.19), but at the threshold set on clean audio 97-100% of the *real* callers are flagged. AAC 32 is the only codec that is nearly harmless (EER 0.167, false alarms 6.6%).
# 3. **The silence shortcut ignores codecs and dies in noise.** Leading silence survives every codec (EER 0.148-0.157), because codecs keep silence silent. White noise at 20 dB fills the silence, every file then has zero leading silence, and the detector says "spoof" for 100% of real files (EER 0.500).
# 4. **The attacker's move works exactly as predicted.** Padding only the fakes with 0.5 s of near-silence makes the silence detector miss 100% of fakes at its clean threshold (EER 0.152 -> 0.304), and costs LFCC on raw audio as well (0.158 -> 0.282, misses 39%). LFCC on trimmed audio, which never saw the silence, is unaffected (0.248 -> 0.250).
# 5. **So the trimmed detector is the honest one.** It is worse on the clean benchmark (24.8% against 15.8%) and the only one an attacker cannot move with a free trick; on channels it fails like the others.
#
# **So:** train and calibrate a voice detector on audio that went through the channel it will hear (phone, voice-note codec, noise), and remove the silence before it learns anything. Numbers on clean ASVspoof audio say nothing about a phone line.
# **Not measured here:** detectors trained with channel augmentation, learned front ends (wav2vec 2.0, AASIST), and real recorded phone calls instead of simulated codecs.

# %%
print(eer_tab.round(3).to_string())
print(thr.pivot(index="channel", columns="detector", values=["false alarms", "misses"]).loc[list(CHANNELS)].round(3).to_string())
print(pad.round(3).to_string())
