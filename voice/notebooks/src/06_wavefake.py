# %% [markdown]
# # Voice 06 · WaveFake: the same sentence, real and re-voiced by seven vocoders
#
# **The situation.** Voice 01 and 05 compared real and fake files that differ in everything: speakers, rooms, microphones, silence. A cleaner test keeps everything but the generator fixed.
# WaveFake does that: each fake is a real LJSpeech recording turned into a mel spectrogram and turned back into sound by a neural **vocoder** (the last stage of most TTS systems). Same speaker, same sentence, same pauses; only the waveform synthesis differs.
#
# **The paper.** J. Frank, L. Schönherr, "WaveFake: A Data Set to Facilitate Audio Deepfake Detection", NeurIPS 2021 Datasets and Benchmarks ([arXiv 2111.02813](https://arxiv.org/abs/2111.02813)).
#
# | section | question |
# |---|---|
# | 0 | The data: 2,000 sentences, the real recording and seven vocoder copies of each |
# | 1 | Does silence still separate them? |
# | 2 | The ASVspoof-trained detectors of voice 01, per vocoder |
# | 3 | Trained on WaveFake: leave one vocoder out |
# | 4 | Lessons |
#
# **Data rules.** LJSpeech is public domain (one reader of public-domain books); WaveFake is CC BY-SA 4.0. No audio is played here.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import audio as A, config as C, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "voice06"; OUT.mkdir(parents=True, exist_ok=True)
REAL_C, FAKE_C = viz.REAL_C, viz.FAKE_C

# %% [markdown]
# ## 0 · The data
#
# 2,000 LJSpeech sentences (every sixth file by name) and, for each, the copies made by seven vocoders trained on LJSpeech.
# All audio is resampled from 22,050 Hz to 16 kHz, the rate the voice 01 detectors were trained at. That removes everything above 8 kHz for real and fake alike (a vocoder trace up there is lost; see the lessons).
#
# | column | meaning |
# |---|---|
# | utt | the sentence (LJSpeech id); the real file and its seven copies share it |
# | vocoder | `real` or the vocoder that made the copy |
# | label | 1 = vocoded (fake) |
# | lead_s@-40, trail_s@-40, dur_s, speech_s | silence numbers as in voice 01 |

# %%
wf, wf_raw, wf_trim = A.wavefake_features()
print(f"{len(wf)} files | {wf.utt.nunique()} sentences | {wf.label.mean():.1%} fake | vocoders: {', '.join(A.VOCODERS)}")
display(wf[wf.utt == wf.utt.iloc[0]][["utt", "vocoder", "label", "lead_s@-40", "trail_s@-40", "dur_s"]].round(3))

# %% [markdown]
# **What it looks like.** One sentence, the real recording and its seven vocoder copies, as spectrograms at the files' own 22,050 Hz (time across, pitch up, bright = loud).
# The words, pauses and pitch line up in all eight: the vocoder only re-draws the fine texture. Above the dashed line (8 kHz) is the band the 16 kHz resampling used below throws away, for real and fake alike; whatever a vocoder leaves up there, the detectors here never see.

# %%
import soundfile as sf
from scipy.signal import spectrogram

ex = wf[wf.utt == wf.utt.iloc[0]].set_index("vocoder").loc[["real", *A.VOCODERS]]
fig, axs = plt.subplots(2, 4, figsize=(16, 5.6), sharex=True, sharey=True)
for a, (v, r) in zip(axs.flat, ex.iterrows()):
    x, sr = sf.read(r.path, dtype="float32")
    f, t, S = spectrogram(x, sr, nperseg=1024, noverlap=768)
    a.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-12), cmap="magma", vmin=-110, vmax=-30, shading="auto")
    a.axhline(8, color="w", ls="--", lw=0.8)
    a.set_title(v, color=REAL_C if v == "real" else FAKE_C, fontsize=11)
for a in axs[:, 0]: a.set_ylabel("kHz")
for a in axs[1]: a.set_xlabel("s")
fig.suptitle(f"LJSpeech {ex.utt.iloc[0]}: the real recording and seven vocoder copies (dashed: 8 kHz, the 16 kHz limit)", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "spectrograms_one_sentence.png", dpi=110); plt.show()

# %% [markdown]
# ## 1 · Does silence still separate them?
#
# A vocoder re-synthesises the real recording frame by frame, so its copy should keep the real pauses. Per vocoder: the median difference in leading silence between a copy and its own original, and the AUC of each silence number alone for real vs that vocoder (0.5 = no information; the direction is not fixed here, so values far below 0.5 also separate).

# %%
real = wf[wf.label == 0].set_index("utt")
rows = []
for v in A.VOCODERS:
    f = wf[wf.vocoder == v].set_index("utt").loc[real.index]
    d = wf[(wf.vocoder == v) | (wf.label == 0)]
    rows.append({"vocoder": v, "median |lead copy - lead real|, s": float((f["lead_s@-40"] - real["lead_s@-40"]).abs().median()),
                 "median dur copy - real, s": float((f.dur_s - real.dur_s).median()),
                 **{f"AUC {c}": ST.auc(d.label, d[c]) for c in ["lead_s@-40", "trail_s@-40", "dur_s"]}})
sil = pd.DataFrame(rows)
display(sil.round(3))

# %% [markdown]
# ## 2 · The ASVspoof-trained detectors, per vocoder
#
# The three detectors of voice 01, fitted on ASVspoof 2019 LA train and unchanged: silence + duration, LFCC raw, LFCC trimmed.
# For each vocoder: EER of real LJSpeech vs that vocoder's copies (50% = chance; above 50% = backwards). One reader, so no bootstrap over speakers; no CI is computed here.

# %%
la = {p: A.features(p) for p in ["train", "eval"]}
LA = {p: t[0] for p, t in la.items()}
SIL = ["lead_s@-40", "trail_s@-40", "dur_s"]
DET = {"silence + duration": (LA["train"][SIL].to_numpy(), la["eval"][0][SIL].to_numpy(), wf[SIL].to_numpy()),
       "LFCC raw": (la["train"][1], la["eval"][1], wf_raw),
       "LFCC trimmed": (la["train"][2], la["eval"][2], wf_trim)}


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


rows = []
for name, (Xtr, Xev, Xw) in DET.items():
    m = model().fit(Xtr, LA["train"].label)
    rows.append({"detector": name, "tested on": "LA eval (benchmark)", "EER": A.eer(LA["eval"].label, m.predict_proba(Xev)[:, 1])})
    s = m.predict_proba(Xw)[:, 1]
    for v in A.VOCODERS:
        k = ((wf.vocoder == v) | (wf.label == 0)).to_numpy()
        rows.append({"detector": name, "tested on": v, "EER": A.eer(wf.label[k], s[k])})
    rows.append({"detector": name, "tested on": "all seven", "EER": A.eer(wf.label, s)})
la_tab = pd.DataFrame(rows).pivot(index="tested on", columns="detector", values="EER").loc[["LA eval (benchmark)", *A.VOCODERS, "all seven"]]
display(la_tab.round(3))

# %% [markdown]
# ## 3 · Trained on WaveFake: leave one vocoder out
#
# Can the same features learn vocoder traces, and do they carry to a vocoder never seen in training?
# The 2,000 sentences are split in half. Train: the real recordings of half A and the copies of half A by six vocoders. Test: the real recordings of half B against half B's copies by the **seventh** vocoder.
# Splitting by sentence means the model never sees the test sentence, real or fake. The real class is upweighted so both classes count equally in training.
#
# The same for "seen": the seventh vocoder's half-A copies are added to the training set, to show the cost of novelty.

# %%
viz.pipeline_diagram([("LJSpeech", "one reader"), ("half A", "real + 6 vocoders"), ("LFCC", "120 numbers"), ("logistic\nregression", "balanced"),
                      ("half B", "real vs the 7th\nvocoder (unseen)")], title="Leave one vocoder out, split by sentence", width=2.4)
plt.savefig(OUT / "design.png", dpi=120, bbox_inches="tight"); plt.show()

rng = np.random.default_rng(0)
utts = np.array(sorted(wf.utt.unique()))
half_a = set(rng.choice(utts, len(utts) // 2, replace=False))
in_a = wf.utt.isin(half_a).to_numpy()
rows = []
for name, (_, _, Xw) in DET.items():
    for v in A.VOCODERS:
        te = ~in_a & ((wf.vocoder == v) | (wf.label == 0)).to_numpy()
        for setting, tr in [("unseen", in_a & (wf.vocoder != v).to_numpy()), ("seen", in_a)]:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")).fit(Xw[tr], wf.label[tr])
            rows.append({"detector": name, "held-out vocoder": v, "setting": setting, "EER": A.eer(wf.label[te], m.predict_proba(Xw[te])[:, 1])})
lovo = pd.DataFrame(rows)
lovo_tab = lovo.pivot_table(index="held-out vocoder", columns=["detector", "setting"], values="EER").loc[A.VOCODERS]
display(lovo_tab.round(3))

fig, ax = plt.subplots(figsize=(10, 3.6))
d = lovo[lovo.detector == "LFCC raw"].pivot(index="held-out vocoder", columns="setting", values="EER").loc[A.VOCODERS]
xx = np.arange(len(A.VOCODERS))
ax.bar(xx - 0.2, d.seen, 0.4, label="seen in training")
ax.bar(xx + 0.2, d.unseen, 0.4, label="held out (unseen)")
ax.set_xticks(xx, A.VOCODERS, rotation=20); ax.set_ylabel("EER (0.5 = chance)"); ax.set_title("LFCC raw trained on WaveFake: real vs one vocoder, test sentences unseen")
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "lovo.png", dpi=120); plt.show()

# %% [markdown]
# ## 4 · Lessons
#
# Run 2026-11-22 (under a minute on CPU once features are cached; about 1 min to cache 16,000 files). One reader, one split by sentence, one seed. The cell below prints the numbers.
#
# 1. **A vocoder copy keeps the real pauses, so the silence shortcut is gone.** The median difference in leading silence between a copy and its own original is 0.00 s for all seven vocoders, and durations differ by 5-7 ms (one analysis hop). The ASVspoof-trained silence detector scores EER 0.497-0.503: chance. Trailing silence keeps a little information (AUC 0.61-0.64; see lesson 5).
# 2. **Benchmark-trained LFCC transfers partly.** EER 0.303-0.491 per vocoder (raw), against 0.171 on LA eval. Multi-band MelGAN is at chance (0.491); Parallel WaveGAN is the easiest (0.303).
# 3. **Trained on WaveFake, LFCC finds every vocoder, even unseen ones.** Leave one vocoder out, split by sentence: EER 0.005-0.065 (raw) on the held-out vocoder, against 0.005-0.058 when it was seen. Novelty costs at most 0.015 here. Caveat: four of the seven vocoders are MelGAN variants, so a held-out MelGAN has close siblings in training; WaveGlow (0.048 unseen) and HiFi-GAN (0.065) are the fairer unseen cases.
# 4. **Why this is easier than In-the-Wild (voice 05, EER 0.575 from the benchmark):** one reader, one microphone, and every fake made from a real recording of that reader. The real class is a single, narrow distribution, so "not LJSpeech's own recording chain" is learnable. HYPOTHESIS: a detector trained this way learns the recording chain of LJSpeech as much as the vocoder; a second reader would test it.
# 5. **The silence + duration detector trained on WaveFake (EER 0.40-0.42, HiFi-GAN 0.57) picks up only the 5 ms of padding and a slightly longer trailing silence the vocoders add.** It is not a useful detector, and its HiFi-GAN score above 0.5 shows the padding goes the other way for that vocoder.
# 6. **Resampling caveat:** everything was scored at 16 kHz to match the ASVspoof models, so vocoder traces above 8 kHz were thrown away. The in-domain EERs are already low without them.

# %%
print(sil.round(3).to_string(index=False))
print(la_tab.round(3).to_string())
print(lovo_tab.round(3).to_string())
