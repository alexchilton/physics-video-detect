# %% [markdown]
# # Voice 01 · The silence shortcut: a fake-voice detector that listens to nothing
#
# **The problem.** A cloned voice on the phone can now ask a bank clerk or a relative for money. Detectors for synthetic speech are trained and compared on public benchmarks, and the most used one is **ASVspoof 2019 LA** (logical access: text-to-speech and voice-conversion attacks).
#
# **The claim to test.** Müller et al. (Interspeech 2021, "Speech is Silver, Silence is Golden") reported that on ASVspoof 2019 the *length of the silence before the first word* separates real from fake speech almost on its own.
# If that is true, a detector can score well without hearing a single word, and a benchmark score says little about real calls.
#
# **What this notebook does.**
#
# | section | question |
# |---|---|
# | 0 | What is in ASVspoof 2019 LA? |
# | 1 | Toy: can a detector score perfectly on identical audio? |
# | 2 | What does "leading silence" look like in a waveform? |
# | 3 | How different are real and fake files in silence alone? |
# | 4 | The three-number detector: leading silence, trailing silence, duration |
# | 5 | A real front end (LFCC, the official baseline features), trained on raw and on silence-trimmed audio |
# | 6 | Which attacks does the shortcut cover? |
# | 7 | Lessons |
#
# It is the audio twin of two leaks met earlier in this repository: the video frame rate that separated real from generated clips (AUC 0.000 in notebook 03 of the main project) and the `display_aspect_ratio` header field in the DFDC tutorial.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_BOOT = 200 if QUICK else 1000

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import audio as A, config as C, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "voice01"; OUT.mkdir(parents=True, exist_ok=True)
REAL_C, FAKE_C = viz.REAL_C, viz.FAKE_C

# %% [markdown]
# ## 0 · The data
#
# ASVspoof 2019 LA (Edinburgh DataShare, ODC-By licence): 16 kHz utterances of VCTK speakers reading sentences.
# Each file is **bona fide** (a real recording) or **spoof** (made by a TTS or VC system).
#
# | partition | attacks | speakers | used for |
# |---|---|---|---|
# | train | A01-A06 | 20 | fitting |
# | dev | A01-A06 | 10 (other people) | checking |
# | eval | A07-A19 (A16 = A04, A19 = A06; the rest unseen) | 67 (other people) | the test |
#
# Speakers never cross partitions, so a model cannot pass by recognising voices. That is the benchmark's built-in protection against one leak; it does not protect against the one in this notebook.
#
# Protocol columns: `speaker`, `file`, `attack` (A01-A19 or `bonafide`), `label` (1 = spoof). Silence columns are added in section 3.

# %%
tab = {p: A.features(p) for p in ["train", "dev", "eval"]}
T = {p: t[0] for p, t in tab.items()}
for p, t in T.items():
    print(f"{p:5s} {len(t):6d} files | spoof {t.label.mean():.0%} | speakers {t.speaker.nunique()} | attacks {sorted(t.attack.unique())}")
display(T["train"][["speaker", "file", "attack", "label"]].head(4))
display(pd.DataFrame({"attack": list(A.ATTACKS), "what": list(A.ATTACKS.values())}).set_index("attack").T)

# %% [markdown]
# ## 1 · Toy: a perfect score on identical audio
#
# Take **one** real utterance. Make 40 copies. Give 20 copies 0.4 s of silence at the start and call them "real". Give the other 20 no leading silence and call them "fake".
# The *speech* in all 40 files is the same, sample for sample. Then train the official kind of front end (LFCC features, logistic regression) on 30 and test on 10.

# %%
rng = np.random.default_rng(0)
x0 = A.trim(A.load(T["train"][T["train"].label == 0].path.iloc[0]))
def copy(lead):
    noise = rng.normal(0, 1e-4, int(lead * A.SR) + len(x0) + 1600).astype(np.float32)
    noise[int(lead * A.SR): int(lead * A.SR) + len(x0)] += x0
    return noise
Xt = np.stack([A.lfcc_stats(copy(0.4)) for _ in range(20)] + [A.lfcc_stats(copy(0.0)) for _ in range(20)])
yt = np.r_[np.zeros(20), np.ones(20)].astype(int)
idx = rng.permutation(40); tr, te = idx[:30], idx[30:]
toy = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xt[tr], yt[tr])
print(f"toy test AUC: {ST.auc(yt[te], toy.predict_proba(Xt[te])[:, 1]):.2f} on 10 files whose speech is identical")
moved = A.lfcc_stats(copy(0.4))
print(f"a 'fake' copy given 0.4 s of leading silence now scores P(spoof) = {toy.predict_proba(moved[None])[0, 1]:.2f}")

# %% [markdown]
# **What happened.** The model reached a perfect score while every file said the same words in the same voice. It learned "silence at the start = real", because silence changes the average of the LFCCs (quiet frames have very different cepstra).
# Put silence in front of a fake and it becomes "real". That is the whole lesson in miniature; the rest of the notebook asks whether ASVspoof 2019 has this property.

# %% [markdown]
# ## 2 · What leading silence looks like

# %%
fig, axs = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
for ax, lab, c in [(axs[0], 0, REAL_C), (axs[1], 1, FAKE_C)]:
    r = T["train"][T["train"].label == lab].iloc[3]
    x = A.load(r.path); t = np.arange(len(x)) / A.SR
    ax.plot(t, x, color=c, lw=0.5)
    s = A.silence(x)
    ax.axvspan(0, s["lead_s"], color="#fefcbf", alpha=0.8, label=f"leading silence {s['lead_s']:.2f} s")
    ax.axvspan(s["dur_s"] - s["trail_s"], s["dur_s"], color="#e2e8f0", alpha=0.8, label=f"trailing silence {s['trail_s']:.2f} s")
    ax.set_title(f"{'bona fide' if lab == 0 else 'spoof (' + r.attack + ')'} · {r.file}", loc="left", fontsize=10); ax.legend(loc="upper right", fontsize=8)
axs[1].set_xlabel("seconds"); plt.tight_layout(); plt.show()
x = A.load(T["train"].path.iloc[0]); db = A.frame_db(x)
fig, ax = plt.subplots(figsize=(12, 2.4))
ax.plot(np.arange(len(db)) * 0.01, db, color="k", lw=0.8)
for t_, c in zip(A.THRESHOLDS, ["#c53030", "#2f855a", "#2b6cb0"]):
    ax.axhline(t_, color=c, ls="--", lw=1, label=f"{int(t_)} dB")
ax.set(xlabel="seconds", ylabel="frame energy, dB re loudest", title="the silence rule: a frame is speech if it is within X dB of the loudest frame (X tested at 30, 40, 50)")
ax.legend(fontsize=8, ncol=3); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3 · Silence alone, real against fake

# %%
fig, axs = plt.subplots(1, 3, figsize=(15, 3.4))
for ax, col in zip(axs, ["lead_s@-40", "trail_s@-40", "dur_s"]):
    for lab, c, name in [(0, REAL_C, "bona fide"), (1, FAKE_C, "spoof")]:
        v = T["eval"].loc[T["eval"].label == lab, col]
        ax.hist(v.clip(upper=np.quantile(T["eval"][col], 0.99)), bins=60, alpha=0.55, color=c, density=True, label=name)
    ax.set(title=f"eval: {col}", xlabel="seconds"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
single = []
for p in ["train", "eval"]:
    for col in ["lead_s@-30", "lead_s@-40", "lead_s@-50", "trail_s@-40", "dur_s", "speech_s"]:
        t = T[p]
        a = ST.auc(t.label, -t[col])           # sign: less silence / shorter = more spoof-like
        single.append({"partition": p, "feature": col, "AUC (one number, no training)": max(a, 1 - a),
                       "direction": "spoof has LESS" if a >= 0.5 else "spoof has MORE"})
display(pd.DataFrame(single).round(3))

# %% [markdown]
# **How to read the table.** Each row is one number per file, no model at all. An AUC of 0.5 means useless; 1.0 means it alone separates real from fake.
# `speech_s` is the length of the speech itself (file minus leading and trailing silence): if it is near 0.5 while leading silence is high, the shortcut is the silence, not the speaking rate.

# %% [markdown]
# ## 4 · The three-number detector
#
# Logistic regression on leading silence, trailing silence and duration (threshold −40 dB), trained on **train** (attacks A01-A06), tested on **eval** (attacks A07-A19, other speakers).
# Reported as EER (equal error rate: the operating point where false alarms = misses; 50% = chance; ASVspoof's main metric) and AUC, with 95% CIs from a bootstrap over speakers.

# %%
def fit_eval(Xtr, ytr, Xev, name):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xtr, ytr)
    s = m.predict_proba(Xev)[:, 1]
    ev = T["eval"]
    rows = [{"detector": name, "attack": "all", "EER": A.eer(ev.label, s),
             **dict(zip(["AUC", "lo", "hi"], ST.bootstrap_ci(ST.auc, ev.label.to_numpy(), s, ev.speaker.to_numpy(), N_BOOT)))}]
    for a in sorted(ev.attack.unique()):
        if a == "bonafide":
            continue
        m_ = (ev.attack == a) | (ev.label == 0)
        rows.append({"detector": name, "attack": a, "EER": A.eer(ev.label[m_], s[m_]), "AUC": ST.auc(ev.label[m_], s[m_])})
    return pd.DataFrame(rows), s

SIL = {t: [f"lead_s@{int(t)}", f"trail_s@{int(t)}", "dur_s"] for t in A.THRESHOLDS}
res = []
for t, cols in SIL.items():
    r, _ = fit_eval(T["train"][cols], T["train"].label, T["eval"][cols], f"silence + duration @ {int(t)} dB")
    res.append(r)
r, _ = fit_eval(T["train"][["lead_s@-40"]], T["train"].label, T["eval"][["lead_s@-40"]], "leading silence only")
res.append(r)
sil = pd.concat(res)
display(sil[sil.attack == "all"].round(3))

# %% [markdown]
# **How to read it.** A detector that never hears a word, trained on six attacks, scored on thirteen mostly unseen attacks and other speakers.
# The three thresholds show the result does not hinge on one choice of "silence".

# %% [markdown]
# ## 5 · A real front end, with and without the silence
#
# LFCC (linear-frequency cepstral coefficients) are the official ASVspoof 2019 baseline features: a spectrum on a *linear* frequency scale, so the high frequencies where vocoders leave traces are kept.
# We summarise each file by the mean and standard deviation of 60 LFCCs over time (120 numbers) and fit logistic regression, twice:
# * on the raw files, silence included;
# * on the same files with leading and trailing silence cut off (same −40 dB rule for real and fake).
#
# If the raw model is much better than the trimmed one, part of its skill was the silence.

# %%
raw_tr, raw_ev = tab["train"][1], tab["eval"][1]
trim_tr, trim_ev = tab["train"][2], tab["eval"][2]
r_raw, s_raw = fit_eval(raw_tr, T["train"].label, raw_ev, "LFCC, raw audio")
r_trim, s_trim = fit_eval(trim_tr, T["train"].label, trim_ev, "LFCC, silence trimmed")
r_both, _ = fit_eval(np.c_[trim_tr, T["train"][SIL[-40.0]]], T["train"].label, np.c_[trim_ev, T["eval"][SIL[-40.0]]],
                     "LFCC trimmed + silence numbers")
allr = pd.concat([sil, r_raw, r_trim, r_both])
display(allr[allr.attack == "all"].drop(columns="attack").round(3).reset_index(drop=True))
allr.to_csv(OUT / "eer_auc.csv", index=False)

# %% [markdown]
# ## 6 · Which attacks does the shortcut cover?
#
# Per eval attack: EER of the silence-only detector against the LFCC detector on raw and on trimmed audio.
# A hypothesis to check (Fable's, before seeing data): **voice conversion** keeps the silence of the source recording, so silence should separate TTS attacks better than VC attacks.

# %%
per = allr[allr.attack != "all"].pivot(index="attack", columns="detector", values="EER")
per = per[["silence + duration @ -40 dB", "LFCC, raw audio", "LFCC, silence trimmed"]]
per.insert(0, "kind", [A.ATTACKS[a].split(",")[0] for a in per.index])
display(per.round(3))
fig, ax = plt.subplots(figsize=(12, 3.6))
xs = np.arange(len(per))
for i, (col, c) in enumerate(zip(per.columns[1:], ["#d69e2e", "#2b6cb0", "#805ad5"])):
    ax.bar(xs + (i - 1) * 0.27, per[col], width=0.27, color=c, label=col)
ax.set_xticks(xs, [f"{a}\n{k}" for a, k in zip(per.index, per.kind)], fontsize=8); ax.axhline(0.5, ls=":", color="k")
ax.set(ylabel="EER (lower = better detector)", title="per attack: silence alone vs LFCC on raw vs trimmed audio"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
kind = per.groupby("kind")[per.columns[1:]].median()
display(kind.round(3))

# %% [markdown]
# ## 7 · Lessons
#
# Computed from the tables above.

# %%
a = allr[allr.attack == "all"].set_index("detector")
print(f"leading silence alone, trained on A01-A06, eval EER {a.loc['leading silence only', 'EER']:.1%}, AUC {a.loc['leading silence only', 'AUC']:.3f}")
print(f"silence + duration (-40 dB): eval EER {a.loc['silence + duration @ -40 dB', 'EER']:.1%}")
print(f"LFCC raw {a.loc['LFCC, raw audio', 'EER']:.1%} -> trimmed {a.loc['LFCC, silence trimmed', 'EER']:.1%} EER")

# %% [markdown]
# 1. **Measure the cheapest number first.** Before any network, a silence meter tells you how much of a benchmark is about the recordings rather than the voices.
# 2. **A benchmark split can be clean on one axis and leaky on another.** ASVspoof separates speakers perfectly; the leak is in how real and fake files were *cut*.
# 3. **Trim, then compare.** The honest score of a front end is the one on trimmed audio, reported next to the raw one.
# 4. **Real calls have their own silence.** A detector that learned the benchmark's silence pattern will meet a phone line's silence, music on hold, and a fraudster's editing.
# 5. **Same failure, every medium:** frame rate in our video data, a header field in DFDC, silence here. The fix is always the same: same preprocessing for both classes and a nuisance baseline in every table.
#
# Next (voice 02): stronger front ends (spectrogram CNN, wav2vec2 features, AASIST) trained on ASVspoof and tested on real-world fakes of public figures (In-the-Wild).
#
# ## Caveats
#
# * Logistic regression on LFCC statistics is much weaker than the networks in the literature; it is used so that "raw vs trimmed" is the only difference.
# * The silence rule is an energy threshold; real voice-activity detectors are smarter, which would make the shortcut cleaner, not weaker.
# * CIs come from a bootstrap over the eval speakers; per-attack EERs have no CI.
