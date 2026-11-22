# %% [markdown]
# # Voice 05 · From the benchmark to the wild: do ASVspoof detectors hear real-world fakes?
#
# **The situation.** Voice 01 built two fake-voice detectors on ASVspoof 2019 LA: one that hears only silence (leading and trailing silence, duration) and one on LFCC, the official baseline features.
# Both did well on the benchmark's own test set. A detector is only useful if it works on fakes found in the wild: politicians' and celebrities' voices cloned from public recordings, posted online.
#
# **The paper.** N. M. Müller, P. Czempin, F. Dieckmann, A. Froghyar, K. Böttinger, "Does Audio Deepfake Detection Generalize?", Interspeech 2022 ([arXiv 2203.16263](https://arxiv.org/abs/2203.16263)).
# It collected **In-the-Wild**: public figures (58 in the paper; `meta.csv` names 54), 20.8 h of real speech and 17.2 h of deepfakes found online, and showed that models trained on ASVspoof 2019 lose most of their skill on it.
#
# | section | question |
# |---|---|
# | 0 | The data |
# | 1 | Is the silence shortcut there in the wild? |
# | 2 | ASVspoof-trained detectors scored on In-the-Wild |
# | 3 | The same features trained on In-the-Wild itself (speaker-disjoint) |
# | 4 | Lessons |
#
# **Data rules.** In-the-Wild is public (Fraunhofer AISEC, no form). It contains real people's voices; this notebook plays no audio and prints no speaker names, only counts and scores.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_BOOT = 200 if QUICK else 1000

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import audio as A, config as C, stats as ST, viz
C.seed_everything()
OUT = C.OUTPUTS / "voice05"; OUT.mkdir(parents=True, exist_ok=True)
REAL_C, FAKE_C = viz.REAL_C, viz.FAKE_C

# %% [markdown]
# ## 0 · The data
#
# | data | what | used for |
# |---|---|---|
# | ASVspoof 2019 LA train | 25,380 files, 20 VCTK speakers reading sentences, attacks A01-A06 | fitting (sections 1-2) |
# | ASVspoof 2019 LA eval | 71,237 files, 67 other speakers, attacks A07-A19 | the benchmark score, for comparison |
# | In-the-Wild | 31,779 files from 54 public figures (by `meta.csv`), real speech and online deepfakes; 16 kHz mono | the test (section 2); fitting and test by speaker groups (section 3) |
#
# Columns: `speaker` (a public figure; not printed), `label` (1 = spoof), `lead_s@-40` / `trail_s@-40` (seconds of leading / trailing silence at the −40 dB rule of voice 01), `dur_s` (file length), `speech_s` (length without the silences).

# %%
la = {p: A.features(p) for p in ["train", "eval"]}
LA = {p: t[0] for p, t in la.items()}
itw, itw_raw, itw_trim = A.in_the_wild_features()
print(f"In-the-Wild: {len(itw)} files | spoof {itw.label.mean():.1%} | speakers {itw.speaker.nunique()} | "
      f"real {itw[itw.label == 0].dur_s.sum() / 3600:.1f} h, fake {itw[itw.label == 1].dur_s.sum() / 3600:.1f} h")
spk = itw.groupby("speaker").label.agg(["size", "mean"])
print(f"speakers with both real and fake files: {int(((spk['mean'] > 0) & (spk['mean'] < 1)).sum())} of {len(spk)}")
display(itw[["label", "lead_s@-40", "trail_s@-40", "dur_s", "speech_s"]].head(4))

# %% [markdown]
# ## 1 · Is the silence shortcut there in the wild?
#
# On ASVspoof 2019 LA, real files start with more silence than fakes (voice 01). If that is a property of the benchmark's recording, not of fake speech, In-the-Wild need not have it.
# Below: the median silence by label, and the AUC of each number alone (sign chosen so that less silence or a shorter file = more spoof-like, as in voice 01; 0.5 = no information, below 0.5 = the opposite direction).

# %%
cols = ["lead_s@-40", "trail_s@-40", "dur_s", "speech_s"]
rows = []
for name, t in [("ASVspoof LA eval", LA["eval"]), ("In-the-Wild", itw)]:
    for c in cols:
        rows.append({"data": name, "number": c, "median real": t[t.label == 0][c].median(), "median fake": t[t.label == 1][c].median(),
                     "AUC (less = spoof)": ST.auc(t.label, -t[c])})
sil = pd.DataFrame(rows)
display(sil.round(3))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for a, (name, t) in zip(ax, [("ASVspoof LA eval", LA["eval"]), ("In-the-Wild", itw)]):
    bins = np.linspace(0, 1.5, 61)
    a.hist(t[t.label == 0]["lead_s@-40"].clip(0, 1.5), bins, density=True, alpha=0.6, color=REAL_C, label="real")
    a.hist(t[t.label == 1]["lead_s@-40"].clip(0, 1.5), bins, density=True, alpha=0.6, color=FAKE_C, label="fake")
    a.set(title=name, xlabel="leading silence, s (clipped at 1.5)")
ax[0].set_ylabel("density"); ax[0].legend()
plt.tight_layout(); plt.savefig(OUT / "silence.png", dpi=120); plt.show()

# %% [markdown]
# ## 2 · ASVspoof-trained detectors on In-the-Wild
#
# The detectors of voice 01, fitted on LA train, unchanged:
# * **silence + duration** (3 numbers, logistic regression);
# * **LFCC raw** (mean and standard deviation of 60 LFCCs, 120 numbers);
# * **LFCC trimmed** (the same on audio with the silences cut off).
#
# Scored on LA eval (the benchmark) and on In-the-Wild. EER = the operating point where false alarms = misses (50% = chance; above 50% = the detector has the direction backwards). AUC with a 95% CI from a bootstrap over speakers.

# %%
viz.pipeline_diagram([("ASVspoof 2019 LA", "train: 20 speakers\nreading sentences"), ("features", "silence / LFCC"), ("logistic\nregression", "fitted once"),
                      ("LA eval", "the benchmark"), ("In-the-Wild", "online fakes of\npublic figures")], title="Train on the benchmark, test in the wild", width=2.4)
plt.savefig(OUT / "design.png", dpi=120, bbox_inches="tight"); plt.show()

SIL = ["lead_s@-40", "trail_s@-40", "dur_s"]
DET = {"silence + duration": (LA["train"][SIL].to_numpy(), LA["eval"][SIL].to_numpy(), itw[SIL].to_numpy()),
       "LFCC raw": (la["train"][1], la["eval"][1], itw_raw),
       "LFCC trimmed": (la["train"][2], la["eval"][2], itw_trim)}


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


rows, scores = [], {}
for name, (Xtr, Xev, Xw) in DET.items():
    m = model().fit(Xtr, LA["train"].label)
    for data, t, X in [("LA eval", LA["eval"], Xev), ("In-the-Wild", itw, Xw)]:
        s = m.predict_proba(X)[:, 1]
        scores[(name, data)] = s
        auc, lo, hi = ST.bootstrap_ci(ST.auc, t.label.to_numpy(), s, t.speaker.to_numpy(), N_BOOT)
        rows.append({"detector": name, "tested on": data, "EER": A.eer(t.label, s), "AUC": auc, "lo": lo, "hi": hi})
transfer = pd.DataFrame(rows)
display(transfer.round(3))

# %% [markdown]
# ## 3 · The same features, trained on In-the-Wild itself
#
# Is the failure in section 2 a failure of the features, or of the training data? Here each detector is fitted on In-the-Wild, with 5-fold cross-validation **by speaker** (a person's files are never in both the training and the test fold), so it cannot pass by recognising voices.

# %%
g = itw.speaker.to_numpy()
y = itw.label.to_numpy()
rows = []
for name, (_, _, Xw) in DET.items():
    s = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(Xw, y, g):
        s[te] = model().fit(Xw[tr], y[tr]).predict_proba(Xw[te])[:, 1]
    auc, lo, hi = ST.bootstrap_ci(ST.auc, y, s, g, N_BOOT)
    rows.append({"detector": name, "trained on": "In-the-Wild (other speakers)", "EER": A.eer(y, s), "AUC": auc, "lo": lo, "hi": hi})
inw = pd.DataFrame(rows)
display(inw.round(3))

fig, ax = plt.subplots(figsize=(7.5, 3.4))
names = list(DET)
la_eer = [transfer[(transfer.detector == n) & (transfer["tested on"] == "LA eval")].EER.item() for n in names]
tw_eer = [transfer[(transfer.detector == n) & (transfer["tested on"] == "In-the-Wild")].EER.item() for n in names]
in_eer = [inw[inw.detector == n].EER.item() for n in names]
xx = np.arange(len(names))
ax.bar(xx - 0.27, la_eer, 0.27, label="trained LA, tested LA eval")
ax.bar(xx, tw_eer, 0.27, label="trained LA, tested In-the-Wild")
ax.bar(xx + 0.27, in_eer, 0.27, label="trained In-the-Wild (other speakers)")
ax.axhline(0.5, ls=":", c="k", lw=1); ax.set_xticks(xx, names); ax.set_ylabel("EER (lower is better; 0.5 = chance)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "eer.png", dpi=120); plt.show()

# %% [markdown]
# ## 4 · Lessons
#
# Run 2026-11-22 (4 min on CPU, features cached after the first run). The cell below prints the numbers.
#
# 1. **The silence shortcut reverses in the wild.** On ASVspoof LA eval, real files start with more silence (median 0.74 s vs 0.04 s; AUC 0.882 for "less silence = fake"). On In-the-Wild the fakes have more (median 0.23 s vs 0.00 s; AUC 0.353 in the same direction). The benchmark's silence came from how its real speech was recorded, not from fake speech.
# 2. **Benchmark-trained detectors are near chance in the wild.** (The silence detector keeps a little: AUC 0.579, CI 0.525-0.626; the LFCC raw AUC 0.397 has a CI of 0.273-0.552, which includes chance.) EER on LA eval -> In-the-Wild: silence + duration 0.273 -> 0.439, LFCC raw 0.171 -> 0.575 (AUC 0.397: more often wrong than right), LFCC trimmed 0.265 -> 0.500. This is the paper's finding, reproduced with simple features: the best benchmark detector is the worst one in the wild.
# 3. **The features are not the problem; the training data is.** The same LFCC features fitted on In-the-Wild itself, with whole speakers held out, reach EER 0.072 (raw) and 0.067 (trimmed), AUC 0.97. Trimming the silence costs nothing here, unlike on ASVspoof.
# 4. **Caveat on point 3 (HYPOTHESIS, not checked):** the online fakes of one person often come from a few sources (one channel, one tool), so a speaker-disjoint split can still share recording chains between folds. A 0.97 in-domain AUC can include a channel shortcut of its own. Testing it needs source metadata In-the-Wild does not provide.
# 5. **For a reader:** a fake-voice detector's benchmark score says little about real-world fakes. Ask what it was trained on, and whether its training fakes and reals were recorded the same way.

# %%
print(sil.round(3).to_string(index=False))
print(transfer.round(3).to_string(index=False))
print(inw.round(3).to_string(index=False))
