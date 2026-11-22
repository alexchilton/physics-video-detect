# %% [markdown]
# # Industry 01 · The detector at the bank: base rates, costs and the threat model
#
# **The problem.** Every other notebook in this repository reports AUC. A bank, an insurer or a newsroom does not buy AUC. It buys a decision on each call, claim or video, at a cost.
# This notebook turns our own detectors' scores into those decisions and asks: **what happens when 1 call in 10,000 is a fake?**
#
# | section | question |
# |---|---|
# | 0 | The setting, and the figures people quote |
# | 1 | Toy: a "99% accurate" detector at realistic base rates |
# | 2 | Our detectors at the false-alarm rates a bank would use, with honest intervals |
# | 3 | How many real examples it takes to *claim* a low false-alarm rate |
# | 4 | Cost: when is a detector worth running, and against what alternative? |
# | 5 | The threat model: where the fake enters |
# | 6 | Lessons |
#
# Runs on the CPU in seconds, from features cached by voice notebook 01 and images notebook 01.

# %%
import os
QUICK = os.environ.get("PVD_QUICK", "1") == "1"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pvd import audio as A, config as C, images as I
C.seed_everything()
OUT = C.OUTPUTS / "industry01"; OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0 · The setting
#
# Figures that open most talks on deepfake fraud. They come from press reports and agency releases collected in `docs/tutorial_ideas_fable_2026-11-21.md`; **we have not re-checked them**, and two kinds must not be mixed:
#
# | figure | kind |
# |---|---|
# | Arup, early 2024: an employee made 15 transfers, about US$25.6 M, after a video call in which the "CFO" and colleagues were deepfakes | one reported case |
# | FTC: US$12.5 bn consumer fraud losses reported for 2024, of which US$2.95 bn imposter scams (all kinds, not only AI) | reported losses |
# | Deloitte: generative-AI-enabled fraud in the US rising from US$12.3 bn (2023) to US$40 bn (2027) | a **forecast**, not a measurement |
#
# None of these says how often a given call *is* a deepfake. That number, the **base rate**, decides everything below, and nobody publishes it. So we vary it.
#
# The setting as a picture: a call asking for a large transfer reaches the bank; a detector scores it; above a threshold the bank calls back on a number it already holds; then it pays or blocks.

# %%
from pvd import viz
viz.pipeline_diagram([("caller", "voice or video call"), ("bank app", "audio / video stream"), ("detector", "score per call"),
                      ("alarm?", "score > threshold"), ("call-back", "known number"), ("decision", "pay or block")],
                     title="Where a deepfake detector sits in a bank's transfer check", width=2.2)
plt.savefig(OUT / "call_flow.png", dpi=120, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 1 · Toy: "99% accurate" at a realistic base rate
#
# A detector that catches 99% of fakes (true positive rate, TPR) and wrongly flags 1% of real calls (false positive rate, FPR). 10,000 calls.
# **Precision** = of the calls it flags, the share that really are fakes.

# %%
def per_10k(prev, tpr, fpr, n=10_000):
    fakes = n * prev
    tp, fp = fakes * tpr, (n - fakes) * fpr
    return {"base rate": prev, "fakes in 10,000": fakes, "fakes caught": tp, "false alarms": fp,
            "precision": tp / (tp + fp), "alarms that are wrong": fp / (tp + fp)}


toy = pd.DataFrame([per_10k(p, 0.99, 0.01) for p in [0.1, 0.01, 0.001, 0.0001]])
display(toy.round(4))

# 10,000 calls as 10,000 dots: 1 fake (red, caught), the real calls the detector flags (orange), the rest (grey)
rng_dots = np.random.default_rng(0)
grid = np.zeros(10_000, int); fa = rng_dots.choice(np.arange(1, 10_000), int(round(9_999 * 0.01)), replace=False)
grid[fa] = 1; grid[rng_dots.integers(10_000)] = 2
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
cm = plt.matplotlib.colors.ListedColormap(["#e2e8f0", "tab:orange", "tab:red"])
ax[0].imshow(grid.reshape(100, 100), cmap=cm, vmin=0, vmax=2, interpolation="nearest")
fy, fx = divmod(int(np.flatnonzero(grid == 2)[0]), 100)
ax[0].add_patch(plt.Circle((fx, fy), 4, fill=False, color="tab:red", lw=2)); ax[0].annotate("the fraud", (fx, fy), (fx + 8, fy - 10), color="tab:red", fontsize=10, arrowprops=dict(arrowstyle="->", color="tab:red"))
ax[0].set(xticks=[], yticks=[], title=f"10,000 calls, 1 fake: the detector raises {len(fa) + 1} alarms\nred = the fake (caught), orange = real customers flagged")
# the same numbers as a natural-frequency tree
a = ax[1]; a.axis("off"); a.set(xlim=(0, 10), ylim=(0, 10))
box = dict(boxstyle="round,pad=0.4", fc="white", ec="grey")
for x, y, t, c in [(1, 5, "10,000 calls", "k"), (4.6, 8, "1 fake", "tab:red"), (4.6, 2, "9,999 real", "k"),
                   (8.4, 9, "0.99 caught\n(alarm)", "tab:red"), (8.4, 7, "0.01 missed", "grey"),
                   (8.4, 3, "100 flagged\n(false alarm)", "tab:orange"), (8.4, 1, "9,899 pass", "grey")]:
    a.text(x, y, t, ha="center", va="center", color=c, fontsize=11, bbox=box)
for (x0, y0), (x1, y1) in [((1.9, 5.3), (3.9, 7.8)), ((1.9, 4.7), (3.9, 2.2)), ((5.3, 8.2), (7.5, 8.9)), ((5.3, 7.8), (7.5, 7.1)),
                           ((5.4, 2.2), (7.4, 2.9)), ((5.4, 1.8), (7.6, 1.1))]:
    a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color="grey"))
a.set_title("The same as a tree: of 101 alarms, 1 is a fraud", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "ten_thousand_calls.png", dpi=110); plt.show()

prev = np.logspace(-5, -0.5, 200)
fig, ax = plt.subplots(figsize=(9, 3.8))
for tpr, fpr, ls in [(0.99, 0.01, "-"), (0.99, 0.001, "--"), (0.9, 0.0001, ":")]:
    p = prev * tpr / (prev * tpr + (1 - prev) * fpr)
    ax.plot(prev, p, ls, label=f"TPR {tpr:.0%}, FPR {fpr:.2%}")
ax.axvline(1e-4, c="grey", lw=0.8); ax.text(1.1e-4, 0.9, "1 fake in 10,000", fontsize=8)
ax.set(xscale="log", xlabel="base rate (share of calls that are fakes)", ylabel="precision: flagged calls that are fakes",
       title="the same detector, different worlds"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** At 1 fake in 10,000 calls, the "99% / 1%" detector raises about 100 false alarms for every real fraud it catches: 99 of 100 alarms are wrong.
# To make most alarms right at that base rate, the false-positive rate must fall to around 0.01%, a hundred times lower. The next section asks whether any of our detectors can *show* such a rate.

# %% [markdown]
# ## 2 · Our detectors at a bank's false-alarm rates
#
# Two detectors from this repository whose test sets have many real examples:
#
# | detector | from | real (negative) test examples |
# |---|---|---|
# | LFCC + logistic regression, synthetic speech | voice 01 (ASVspoof 2019 LA, unseen attacks and speakers) | 7,355 bona fide utterances |
# | CLIP probe, AI-generated images, equalised format and size | images 01 (Tiny GenImage, leave-one-generator-out) | 3,500 real images |
#
# For each, we read the true-positive rate at false-positive rates of 1%, 0.1% and 0.01%, with exact (Clopper-Pearson) 95% intervals on both rates.

# %%
def clopper_pearson(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


# voice: LFCC raw-audio detector, train -> eval (as in voice 01, section 5)
tr, tr_raw, _ = A.features("train")
evt, ev_raw, _ = A.features("eval")
m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(tr_raw, tr.label)
voice = pd.DataFrame({"y": evt.label.to_numpy(), "s": m.predict_proba(ev_raw)[:, 1]})

# images: CLIP probe on equalised images, leave-one-generator-out (as in images 01, detector B)
tiny = I.tiny_rows()
sub = pd.concat([d.sample(500, random_state=0) for _, d in tiny.groupby(["generator", "label"])]).reset_index(drop=True)
X = I.cached_clip("tiny_equal_500", sub.path.tolist(), transform=I.equalise)
s_img = np.full(len(sub), np.nan)
for g in sub.group.unique():
    te = (sub.group == g).to_numpy()
    s_img[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(X[~te], sub.label[~te]).predict_proba(X[te])[:, 1]
images = pd.DataFrame({"y": sub.label.to_numpy(), "s": s_img})

# what the voice detector hears: one real and one synthetic eval utterance, with the detector's score
from scipy.signal import spectrogram
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4), sharey=True)
for a, lab, nm in [(ax[0], 0, "real (bona fide)"), (ax[1], 1, "synthetic")]:
    i = int(np.flatnonzero((evt.label.to_numpy() == lab) & (evt.dur_s.to_numpy() > 3))[0])
    x = A.load(evt.path.iloc[i]); f, t, S = spectrogram(x, 16000, nperseg=512, noverlap=384)
    a.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-10), shading="auto", cmap="magma")
    a.set(title=f"{nm}, {evt.file.iloc[i]}" + ("" if lab == 0 else f" (attack {evt.attack.iloc[i]})") + f": detector score {voice.s.iloc[i]:.2f}",
          xlabel="seconds"); a.title.set_fontsize(9)
ax[0].set_ylabel("kHz"); plt.tight_layout(); plt.savefig(OUT / "spectrograms.png", dpi=110); plt.show()

rows = []
for name, d in [("voice: LFCC, ASVspoof LA eval", voice), ("images: CLIP probe, GenImage", images)]:
    neg, pos = d[d.y == 0].s.to_numpy(), d[d.y == 1].s.to_numpy()
    for target in [0.01, 0.001, 0.0001]:
        th = np.quantile(neg, 1 - target)                    # threshold that flags `target` of real examples
        k_fp, k_tp = int((neg > th).sum()), int((pos > th).sum())
        fl, fh = clopper_pearson(k_fp, len(neg)); tl, th_ = clopper_pearson(k_tp, len(pos))
        rows.append({"detector": name, "target FPR": target, "real examples": len(neg), "false alarms": k_fp,
                     "FPR 95% CI": f"[{fl:.4%}, {fh:.4%}]", "TPR": k_tp / len(pos), "TPR 95% CI": f"[{tl:.3f}, {th_:.3f}]"})
ops = pd.DataFrame(rows)
display(ops)

fig, ax = plt.subplots(figsize=(8, 4))
for name, d in [("voice: LFCC", voice), ("images: CLIP probe", images)]:
    f, t, _ = roc_curve(d.y, d.s)
    ax.plot(np.maximum(f, 1e-5), t, label=name)
for x in [0.01, 0.001, 0.0001]:
    ax.axvline(x, c="grey", lw=0.6, ls=":")
ax.set(xscale="log", xlim=(1e-5, 1), xlabel="false positive rate (log scale)", ylabel="true positive rate",
       title="ROC on a log axis: the left end is where a bank operates"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **How to read it.** On the usual linear ROC plot, the left 1% of the x-axis is a sliver; on a log axis it is where a fraud team lives.
# A detector with a fine AUC can catch almost nothing once false alarms must be rare.
# At 0.01% the "false alarms" column is 0 or 1: the measured rate is then mostly noise, which is section 3.

# %% [markdown]
# ## 3 · How many real examples does a claim need?
#
# With *n* real examples and no false alarm among them, the 95% upper bound on the false-positive rate is about 3/*n* (the "rule of three").
# So the size of the **real** test set limits the lowest false-alarm rate anyone can claim, however good the detector.

# %%
sets = pd.DataFrame([
    ("voice 01/02: ASVspoof 2019 LA eval, bona fide", 7355),
    ("images 01: Tiny GenImage, real images used", 3500),
    ("main project: real video clips", 433),
    ("dfdc 02: DFDC sample, real videos", 77),
    ("dfdc 04: FaceForensics++ originals used", 100),
], columns=["test set", "real examples"])
sets["lowest claimable FPR (0 alarms, 95%)"] = [clopper_pearson(0, n)[1] for n in sets["real examples"]]
sets["real examples needed to claim 0.01%"] = int(np.ceil(np.log(0.05) / np.log(1 - 1e-4)))
display(sets.style.format({"lowest claimable FPR (0 alarms, 95%)": "{:.3%}"}))

# %% [markdown]
# **What to notice.** To claim a false-alarm rate of 0.01% at 95% confidence you need about 30,000 real examples with *no* false alarm, from the population the detector will meet (your customers' calls, not a studio dataset).
# None of the tutorial datasets is close, and most papers do not report this number at all.

# %% [markdown]
# ## 4 · Cost: is the detector worth running?
#
# Illustrative numbers (ASSUMPTIONS, round on purpose; replace with your own):
#
# | quantity | value |
# |---|---|
# | calls that request a large transfer, per year | 100,000 |
# | base rate of deepfake fraud among them | 1 in 10,000 (10 frauds a year) |
# | loss per successful fraud | 50,000 |
# | cost of one false alarm (customer friction, analyst time) | 50 |
# | cost of a call-back on a known number (staff time) | 5 |
# | call-back catches a fraud | 95% (the impostor does not control the victim's real phone) |
#
# Four policies, each costed per year: do nothing; run the voice detector at the threshold that minimises cost; call back on **every** large transfer; call back only when the detector alarms.

# %%
N, PREV, LOSS, FA_COST, CB_COST, CB_CATCH = 100_000, 1e-4, 50_000, 50, 5, 0.95
neg, pos = voice[voice.y == 0].s.to_numpy(), voice[voice.y == 1].s.to_numpy()
ths = np.unique(np.quantile(np.r_[neg, pos], np.linspace(0, 1, 2001)))
fpr = np.array([(neg > t).mean() for t in ths]); tpr = np.array([(pos > t).mean() for t in ths])
fraud, legit = N * PREV, N * (1 - PREV)


def cost_detector(i):
    return fraud * (1 - tpr[i]) * LOSS + legit * fpr[i] * FA_COST


def cost_det_then_callback(i):
    alarms = fraud * tpr[i] + legit * fpr[i]
    return fraud * (1 - tpr[i] * CB_CATCH) * LOSS + alarms * CB_COST


i_det = int(np.argmin([cost_detector(i) for i in range(len(ths))]))
i_dcb = int(np.argmin([cost_det_then_callback(i) for i in range(len(ths))]))
policies = pd.DataFrame([
    {"policy": "do nothing", "frauds missed": fraud, "false alarms / call-backs": 0, "cost per year": fraud * LOSS},
    {"policy": "voice detector alone (cost-optimal threshold)", "frauds missed": fraud * (1 - tpr[i_det]),
     "false alarms / call-backs": legit * fpr[i_det], "cost per year": cost_detector(i_det)},
    {"policy": "call back on every large transfer", "frauds missed": fraud * (1 - CB_CATCH),
     "false alarms / call-backs": N, "cost per year": fraud * (1 - CB_CATCH) * LOSS + N * CB_COST},
    {"policy": "call back when the detector alarms (cost-optimal threshold)", "frauds missed": fraud * (1 - tpr[i_dcb] * CB_CATCH),
     "false alarms / call-backs": fraud * tpr[i_dcb] + legit * fpr[i_dcb], "cost per year": cost_det_then_callback(i_dcb)},
])
display(policies.round(1))
print(f"detector-alone threshold flags {fpr[i_det]:.2%} of real calls and catches {tpr[i_det]:.0%} of fakes;"
      f" detector-then-call-back threshold flags {fpr[i_dcb]:.2%} and catches {tpr[i_dcb]:.0%}")

# %%
fig, ax = plt.subplots(figsize=(9, 3.8))
for prev_, ls in [(1e-3, "-"), (1e-4, "--"), (1e-5, ":")]:
    fr, lg = N * prev_, N * (1 - prev_)
    c = [fr * (1 - tpr[i] * CB_CATCH) * LOSS + (fr * tpr[i] + lg * fpr[i]) * CB_COST for i in range(len(ths))]
    ax.plot(np.maximum(fpr, 1e-5), np.array(c) / 1e3, ls, label=f"base rate {prev_:g}")
ax.set(xscale="log", xlabel="detector false-positive rate at the chosen threshold (log)", ylabel="cost per year (thousands)",
       title="detector + call-back: the best threshold moves with the base rate"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **How to read it.** The detector's value is not its AUC but how much cheaper it makes the *next* step. A call-back is cheap and robust to every media trick; the detector decides who gets one.
# Change the assumptions in the cell above (loss per fraud, base rate) and the best policy changes; that sensitivity is the result to take to a meeting.

# %% [markdown]
# ## 5 · The threat model: where the fake enters

# %%
from IPython.display import Image as IPImage
display(IPImage(filename=str(C.ROOT / "industry/docs/diagrams/remote_id_attacks.png")))   # an output, so GitHub shows it (a markdown link does not render in a private repo)

# %% [markdown]
# * A **presentation attack** shows the fake to a real sensor (a phone screen held up to the camera). Liveness checks look for screens, moiré and replay.
# * An **injection attack** never touches a sensor: a virtual camera or audio driver feeds the generated stream straight into the app. Vendors of identity-check systems report a rising share of injection attacks; we have no data on it here.
# * A deepfake detector sees only the media. The **procedural control** (call back on a number the bank already holds, a second approver, a limit) does not depend on the media at all, which is why section 4 costs it as the baseline.

# %% [markdown]
# ## 6 · What this says
#
# Computed from the tables above.

# %%
t = toy.set_index("base rate")
print(f"'99%/1%' detector at 1 fake in 10,000 calls: {t.loc[1e-4, 'alarms that are wrong']:.1%} of alarms are wrong")
for r in ops.itertuples():
    print(f"{r.detector:32s} target FPR {r._2:.2%}: TPR {r.TPR:.3f} {r._7}  (false alarms {r._4} of {r._3}, FPR CI {r._5})")
print(f"real examples needed to claim FPR <= 0.01% at 95% with zero alarms: {sets['real examples needed to claim 0.01%'].iloc[0]:,}")
best = policies.loc[policies['cost per year'].idxmin()]
print(f"cheapest policy under the stated assumptions: {best.policy} ({best['cost per year']:,.0f} per year vs {policies.iloc[0]['cost per year']:,.0f} for doing nothing)")

# %% [markdown]
# ## Lessons
#
# 1. **Precision depends on the base rate, which nobody publishes.** State the base rate you assume, and show results for several.
# 2. **Read the ROC on a log axis.** The operating region of a fraud team is the left 1% of the usual plot.
# 3. **A low false-alarm rate needs many real examples.** Rule of three: about 30,000 clean real examples to claim 0.01%.
# 4. **Cost the alternative.** A call-back on a known number beats or complements most media detectors, because it does not care how good the fake is.
# 5. **Know where the fake enters.** Injection attacks skip the camera; a detector tuned on camera artefacts may not even get the chance.
#
# ## Caveats
#
# * Costs and base rates are illustrative assumptions, not industry data.
# * The voice detector is a weak baseline on clean studio audio; real calls are noisier (see voice 02 for how detectors fail to transfer).
# * The fraud figures in section 0 are quoted, not re-checked here.
