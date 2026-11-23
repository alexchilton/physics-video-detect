# %% [markdown]
# # Voice 02 · Replayed or synthetic? Two kinds of voice spoof, one shortcut test
#
# **The problem.** Voice notebook 01 attacked a speaker-verification system with *synthetic* speech (text-to-speech and voice conversion: ASVspoof 2019 LA).
# The older and cheaper attack needs no AI at all: **record the victim, play the recording back** to the microphone. ASVspoof 2019 PA ("physical access") is that attack.
#
# | section | question |
# |---|---|
# | 0 | What is in PA? |
# | 1 | A decoder lesson: half the files "do not open" |
# | 2 | Does the silence shortcut exist in replayed speech too? |
# | 3 | LFCC on raw and on trimmed audio, PA train to PA eval |
# | 4 | Which replays are hardest: distance and device quality |
# | 5 | **Transfer:** does a synthetic-speech detector catch replay, and the other way round? |
# | 6 | Lessons |
#
# **Why this matters.** A bank's voice-ID system meets both attacks. If a detector trained on one kind of spoof is blind to the other, "deepfake voice detector" is the wrong name for it.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_BOOT = 200 if QUICK else 1000
N_SUB = 20000 if QUICK else None        # files per partition used for fitting (None = all)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import audio as A, config as C, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "voice02"; OUT.mkdir(parents=True, exist_ok=True)
REAL_C, FAKE_C = viz.REAL_C, viz.FAKE_C

# %% [markdown]
# ## 0 · The data
#
# ASVspoof 2019 PA (Edinburgh DataShare, ODC-By): the same VCTK speakers and sentences as LA, but every file passes through a **simulated room**.
# A bona fide file is the talker speaking in the room. A spoof is a recording of the talker, made by an attacker at some distance, **replayed** through a loudspeaker in the same room.
# Rooms and replays are simulated acoustically, so the challenge could control every factor.
#
# | column | values | meaning |
# |---|---|---|
# | `env` | 3 letters, each a/b/c | room size, reverberation time, talker-to-microphone distance (27 rooms) |
# | `attack` | 2 letters, each A/B/C, or `bonafide` | attacker-to-talker distance when recording; quality of the replay device (A = best) |
#
# Partitions as in LA: 20 speakers in train, other speakers in dev, 67 other speakers in eval. Unlike LA, the *same* nine attack types and 27 rooms occur in every partition, so PA eval tests new speakers, not new attacks.

# %%
P = {p: A.features(p, scenario="PA") for p in ["train", "dev", "eval"]}
L = {p: A.features(p) for p in ["train", "eval"]}
for name, D_ in [("PA", P), ("LA", L)]:
    for p, (t, _, _) in D_.items():
        print(f"{name} {p:5s} {len(t):7d} files | spoof {t.label.mean():.0%} | speakers {t.speaker.nunique():3d} | attacks {t.attack.nunique() - 1}")
display(P["train"][0][["speaker", "file", "env", "attack", "label"]].sample(5, random_state=0))

# %% [markdown]
# **What it looks like.** One speaker in one simulated room (env `aaa`: small room, short reverberation, talker close to the microphone): the bona fide file, a replay with the best attack (`AA`: recorded close, replayed on a good loudspeaker) and the worst (`CC`).
# Spectrograms (time across, pitch up, bright = loud; 16 kHz files, so up to 8 kHz).
# The good replay (`AA`) is hard to tell from the real file by eye. The bad one (`CC`) is smeared in time and patchy across the band, the marks of a cheap loudspeaker and a distant recording.
# A detector has to catch the first kind, and the eye is no help there.

# %%
from scipy.signal import spectrogram

tr = P["train"][0]
ENV = "aaa"
spk = next(s for s in sorted(tr.speaker.unique())
           if all(((tr.speaker == s) & (tr.env == ENV) & (tr.attack == a)).any() for a in ["bonafide", "AA", "CC"]))
fig, axs = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
for a, att in zip(axs, ["bonafide", "AA", "CC"]):
    r = tr[(tr.speaker == spk) & (tr.env == ENV) & (tr.attack == att)].iloc[0]
    x = A.load(r.path)
    f, t, S = spectrogram(x, A.SR, nperseg=512, noverlap=384)
    a.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-12), cmap="magma", vmin=-120, vmax=-40, shading="auto")
    a.set_title(f"{'bona fide' if att == 'bonafide' else 'replay ' + att}  ({r.file})", color=REAL_C if att == "bonafide" else FAKE_C, fontsize=10)
    a.set_xlabel("s")
axs[0].set_ylabel("kHz")
fig.suptitle(f"ASVspoof 2019 PA, speaker {spk}, room {ENV}: talker in the room vs a replay of a recording of the talker", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "spectrograms_replay.png", dpi=110); plt.show()

# %% [markdown]
# ## 1 · Half the files "do not open"
#
# Reading PA with the usual Python audio library (`soundfile`, which wraps libsndfile and libFLAC) fails on about half the files with *"flac decoder lost sync"*.
# The reference `flac -t` tool fails too. It looks like a corrupt download. It is not:
#
# * every FLAC file stores an **MD5 signature of its own decoded samples**;
# * `ffmpeg` decodes the same files, and its output matches that stored MD5 **bit for bit**;
# * the files were written in 2018; the current libFLAC (1.5.0 here) stops at an "out of bounds" residual in some frames. HYPOTHESIS: a stricter check added in a libFLAC release after 2018; we have not bisected the version.
#
# So the data are intact and the newer decoder is stricter. `pvd.audio.load` tries libsndfile, falls back to ffmpeg, and **raises unless the MD5 matches**: a fallback that cannot silently return wrong audio.
# Lesson for any dataset: a tool upgrade can make half of it unreadable, and "drop the files that fail" would have silently removed half the data, unevenly across classes if the failures are not random.

# %%
fails = pd.read_csv(OUT / "decoder_failures.csv") if (OUT / "decoder_failures.csv").exists() else None
if fails is None:
    import soundfile as sf
    rows = []
    t = P["train"][0].sample(2000 if not QUICK else 300, random_state=0)
    for r in t.itertuples():
        try:
            sf.read(r.path, dtype="float32"); ok = True
        except sf.LibsndfileError:
            ok = False
        rows.append({"label": r.label, "attack": r.attack, "libsndfile_ok": ok})
    fails = pd.DataFrame(rows); fails.to_csv(OUT / "decoder_failures.csv", index=False)
display(fails.groupby("label").libsndfile_ok.agg(["mean", "size"]).rename(index={0: "bona fide", 1: "spoof"},
        columns={"mean": "share libsndfile can read", "size": "files tested"}).round(3))

# %% [markdown]
# **Why check by class.** If libsndfile failed mostly on spoofs, dropping the unreadable files would change the class balance and the difficulty of what remains, and every score after that would describe a different dataset.

# %% [markdown]
# ## 2 · Does the silence shortcut exist in replayed speech?
#
# In LA, one number (leading silence) separated real from fake with eval AUC 0.88. Replay is different physics: the attacker's recording is played into the *same* simulated room, so both classes get the room's noise and reverberation tail. A shortcut may shrink, or change direction.

# %%
single = []
for name, D_ in [("LA", L), ("PA", P)]:
    for p in ["train", "eval"]:
        t = D_[p][0]
        for col in ["lead_s@-30", "lead_s@-40", "lead_s@-50", "trail_s@-40", "dur_s", "speech_s"]:
            a = ST.auc(t.label, -t[col])
            single.append({"scenario": name, "partition": p, "feature": col, "AUC": max(a, 1 - a),
                           "direction": "spoof has LESS" if a >= 0.5 else "spoof has MORE"})
single = pd.DataFrame(single)
display(single.pivot_table(index="feature", columns=["scenario", "partition"], values="AUC").round(3))
fig, axs = plt.subplots(1, 2, figsize=(12, 3.2))
for ax, (name, D_) in zip(axs, [("LA", L), ("PA", P)]):
    t = D_["eval"][0]
    for lab, c, nm in [(0, REAL_C, "bona fide"), (1, FAKE_C, "spoof")]:
        ax.hist(t.loc[t.label == lab, "lead_s@-40"].clip(upper=2), bins=60, alpha=0.55, color=c, density=True, label=nm)
    ax.set(title=f"{name} eval: leading silence at −40 dB", xlabel="seconds"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3 · Detectors on PA: silence only, LFCC raw, LFCC trimmed
#
# Same recipe as notebook 01: logistic regression, fitted on train, scored on eval (other speakers), EER and AUC with 95% CIs from a bootstrap over speakers.

# %%
def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)


def score(model, X, ev, name):
    s = model.predict_proba(X)[:, 1]
    a, lo, hi = ST.bootstrap_ci(ST.auc, ev.label.to_numpy(), s, ev.speaker.to_numpy(), N_BOOT)
    return {"detector": name, "EER": A.eer(ev.label, s), "AUC": a, "lo": lo, "hi": hi}, s


def sub(t, X1, X2):
    if N_SUB is None or len(t) <= N_SUB:
        return t, X1, X2
    i = np.random.default_rng(0).choice(len(t), N_SUB, replace=False)
    return t.iloc[i], X1[i], X2[i]


SIL = ["lead_s@-40", "trail_s@-40", "dur_s"]
ptr, ptr_raw, ptr_trim = sub(*P["train"])
pev, pev_raw, pev_trim = P["eval"]
rows, S = [], {}
for name, Xtr, Xev in [("silence + duration", ptr[SIL], pev[SIL]), ("LFCC, raw audio", ptr_raw, pev_raw),
                       ("LFCC, silence trimmed", ptr_trim, pev_trim)]:
    r, S[name] = score(fit(Xtr, ptr.label), Xev, pev, name)
    rows.append(r)
pa_tab = pd.DataFrame(rows)
display(pa_tab.round(3))

# %% [markdown]
# ## 4 · Which replays are hardest?
#
# EER of the raw-audio LFCC detector per attack: rows = how far the attacker stood when recording the victim, columns = replay device quality.
# A hypothesis to check: a close recording (A) played on a good device (A) should be the hardest, because it adds the least of its own sound.

# %%
s = S["LFCC, raw audio"]
grid = pd.DataFrame(index=list("ABC"), columns=list("ABC"), dtype=float)
for a in sorted(pev.attack.unique()):
    if a == "bonafide":
        continue
    m = ((pev.attack == a) | (pev.label == 0)).to_numpy()
    grid.loc[a[0], a[1]] = A.eer(pev.label[m], s[m])
grid.index.name, grid.columns.name = "attacker distance", "device quality"
display(grid.round(3))
fig, ax = plt.subplots(figsize=(4.2, 3.4))
im = ax.imshow(grid.to_numpy(float), cmap="viridis_r", vmin=0)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{grid.iloc[i, j]:.0%}", ha="center", va="center", color="w")
ax.set(xticks=range(3), xticklabels=["A best", "B", "C worst"], yticks=range(3), yticklabels=["A near", "B", "C far"],
       xlabel="replay device quality", ylabel="attacker distance", title="EER per replay attack (LFCC, raw)")
plt.colorbar(im, ax=ax, fraction=0.046); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5 · Transfer: one kind of spoof, the other kind of test
#
# Four detectors (LFCC on raw audio): trained on LA or PA, scored on LA eval or PA eval.
# The two scenarios share speakers' sentences but not the channel: LA files are clean studio audio, PA files all pass through a simulated room, so a detector may also learn "room or no room".
# To keep that from dominating, the transfer is reported **within** each test set: bona fide and spoof of the same scenario, so "room" cannot separate them.

# %%
ltr, ltr_raw, ltr_trim = sub(*L["train"])
lev, lev_raw, lev_trim = L["eval"]
m_la, m_pa = fit(ltr_raw, ltr.label), fit(ptr_raw, ptr.label)
rows = []
for train_name, m in [("LA (synthetic)", m_la), ("PA (replay)", m_pa)]:
    for test_name, Xev, ev in [("LA eval", lev_raw, lev), ("PA eval", pev_raw, pev)]:
        r, _ = score(m, Xev, ev, f"train {train_name} -> {test_name}")
        rows.append(r)
both = fit(np.vstack([ltr_raw, ptr_raw]), np.r_[ltr.label, ptr.label])
for test_name, Xev, ev in [("LA eval", lev_raw, lev), ("PA eval", pev_raw, pev)]:
    r, _ = score(both, Xev, ev, f"train LA + PA -> {test_name}")
    rows.append(r)
xfer = pd.DataFrame(rows)
display(xfer.round(3))

# %% [markdown]
# **How to read it.** The diagonal (train and test on the same scenario) is what papers report. The off-diagonal is what happens when the attack changes.
# An AUC below 0.5 off the diagonal means the detector's idea of "spoof" points the wrong way on the other attack: what makes synthetic speech look fake can make replayed speech look *real*.

# %% [markdown]
# ## 6 · What this says
#
# Computed from the tables above.

# %%
pv = single.pivot_table(index="feature", columns=["scenario", "partition"], values="AUC")
print(f"leading silence (-40 dB), eval AUC: LA {pv.loc['lead_s@-40', ('LA', 'eval')]:.3f}, PA {pv.loc['lead_s@-40', ('PA', 'eval')]:.3f}")
for r in pa_tab.itertuples():
    print(f"PA {r.detector:22s} EER {r.EER:.1%}  AUC {r.AUC:.3f} [{r.lo:.2f}, {r.hi:.2f}]")
print(f"hardest replay attack: {grid.stack().idxmax()} EER {grid.stack().max():.1%}; easiest {grid.stack().idxmin()} EER {grid.stack().min():.1%}")
for r in xfer.itertuples():
    print(f"{r.detector:32s} EER {r.EER:.1%}  AUC {r.AUC:.3f}")
print("libsndfile could read:", fails.groupby("label").libsndfile_ok.mean().round(3).rename({0: "bona fide", 1: "spoof"}).to_dict())

# %% [markdown]
# ## Lessons
#
# 1. **"Voice spoof" is at least two problems.** Synthetic speech and replayed speech leave different traces; check transfer before calling a detector general.
# 2. **Look for the shortcut in every new dataset.** The silence leak is a property of how one dataset was built, so measure it again each time; it can shrink, grow or flip.
# 3. **Verify, then fall back.** When a decoder refuses files, find out why before dropping them; a stored checksum turns "maybe corrupt" into a yes/no answer.
# 4. **Report the attack grid.** One EER hides that a close recording on a good loudspeaker is a different difficulty from a distant one on a cheap speaker.
#
# ## Caveats
#
# * PA 2019 rooms and replays are *simulated*; real replay through phone speakers and real rooms (ASVspoof 2021 PA, real-replay datasets) is harder.
# * Logistic regression on LFCC statistics is a weak front end; it keeps the comparison simple.
# * Per-attack EERs have no CI. One seed.
