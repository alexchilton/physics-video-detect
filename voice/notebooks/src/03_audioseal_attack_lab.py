# %% [markdown]
# # Voice 03 · The AudioSeal attack lab: sign a voice, then try to wash the signature out
#
# **The problem.** Notebooks 01 and 02 tried to *detect* fake speech from the sound alone, and found shortcuts and blind spots.
# The industry's other answer is **watermarking**: the company that makes the voice hides a signature in it, and anyone with the detector can check for it later.
# Meta's **AudioSeal** (ICML 2024, MIT licence) is the open reference: an inaudible mark, a 16-bit message, and a detector that scores *every sample*, so it can say which second of a clip was generated.
#
# | section | question |
# |---|---|
# | 0 | Data, and loading other people's models safely |
# | 1 | Toy: hide 16 bits in a sine wave, then lose them |
# | 2 | AudioSeal on one clip: what the mark looks like, and per-sample localisation |
# | 3 | False alarms: how often is unmarked speech called marked? |
# | 4 | The attack lab: 17 attacks, detection against audio quality |
# | 5 | What this says |
#
# **The key asymmetry.** A mark found is strong evidence. *No* mark found proves nothing: the generator may not sign, or someone washed the mark out. Section 4 measures how cheaply.

# %%
import logging
import os
logging.getLogger("torch._dynamo").setLevel(logging.ERROR)     # AudioSeal's compiled convs recompile per input length; the warnings are noise
QUICK = os.environ.get("PVD_QUICK", "1") == "1"
N_ATTACK = 30 if QUICK else 150        # marked clips (and as many unmarked) per attack
N_FPR = 300 if QUICK else 2000         # unmarked clips for the false-alarm rate

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Audio, display
from scipy.stats import beta
from tqdm.auto import tqdm

from pvd import audio as A, config as C, stats as ST, viz, watermark as W
C.seed_everything()
OUT = C.OUTPUTS / "voice03"; OUT.mkdir(parents=True, exist_ok=True)
REAL_C, FAKE_C = viz.REAL_C, viz.FAKE_C
rng = np.random.default_rng(0)

from IPython.display import Image as IPImage
display(IPImage(filename=str(C.ROOT / "voice/docs/diagrams/watermark_vs_detection.png")))   # an output, so GitHub shows it (a markdown link does not render in a private repo)

# %% [markdown]
# ## 0 · Data, and loading the model safely
#
# **Speech:** bona fide utterances from ASVspoof 2019 LA (VCTK speakers, ODC-By licence; downloaded for notebook 01), 16 kHz.
# For the false-alarm test we also use LA's *spoofed* utterances: synthetic speech from 13 systems that never saw AudioSeal, so they must come out unmarked.
#
# **Loading.** AudioSeal's own loader calls `torch.load(weights_only=False)` on pickled checkpoints, which can execute code.
# We listed the pickles' globals (tensors, OrderedDict, defaultdict, builtins, `typing.Any`, omegaconf config classes) and load them with a **restricted unpickler** that refuses every other name; a test pickle that calls `os.system` is refused.
# See `pvd/watermark.py`.

# %%
ev = A.protocol("eval")
dv = A.protocol("dev")
bona = pd.concat([ev[ev.label == 0], dv[dv.label == 0]]).sample(frac=1, random_state=0).reset_index(drop=True)
spoof = ev[ev.label == 1].sample(500 if not QUICK else 100, random_state=0).reset_index(drop=True)
marked_set = bona.iloc[:N_ATTACK]
unmarked_set = bona.iloc[N_ATTACK:2 * N_ATTACK]
fpr_set = bona.iloc[2 * N_ATTACK:2 * N_ATTACK + N_FPR]
print(f"bona fide pool {len(bona)} | attack lab: {len(marked_set)} marked + {len(unmarked_set)} unmarked (different speakers' files) | false-alarm set {len(fpr_set)} bona fide + {len(spoof)} spoofed")
display(marked_set[["speaker", "file", "attack", "label"]].head(3))
gen, det = W.models()
print("AudioSeal loaded:", sum(p.numel() for p in gen.parameters()) / 1e6, "M generator params,",
      sum(p.numel() for p in det.parameters()) / 1e6, "M detector params")

# %% [markdown]
# ## 1 · Toy: 16 bits in a sine wave
#
# The oldest watermarking idea (spread spectrum). For each of the 16 bits, a fixed pseudo-random ±1 sequence (the *key*). To send the message, add the key sequences, each signed by its bit, at 1% of the signal's amplitude.
# To read it, correlate the received audio with each key sequence: the sign of the correlation is the bit.
# Then low-pass filter the audio at 1 kHz. The key sequences are white noise, so most of their energy sits above 1 kHz, and the filter removes most of the mark: the bits fail.

# %%
T = np.arange(3 * W.SR) / W.SR
host = (0.5 * np.sin(2 * np.pi * 220 * T)).astype(np.float32)
keys = np.random.default_rng(42).choice([-1.0, 1.0], size=(16, len(T))).astype(np.float32)
bits = np.random.default_rng(7).integers(0, 2, 16)
marked_toy = host + 0.005 * ((2 * bits - 1)[:, None] * keys).sum(0)


def read_bits(y):
    c = keys @ (y - y.mean())
    return (c > 0).astype(int), c


rows = []
for name, y in [("marked", marked_toy), ("low-pass 1 kHz", W.lowpass(marked_toy, 1000)), ("MP3 32 kbps", W.mp3(marked_toy, 32))]:
    b, c = read_bits(y)
    rows.append({"signal": name, "bits correct (of 16)": int((b == bits).sum()), "SNR vs marked (dB)": W.snr_db(marked_toy, y) if name != "marked" else np.inf})
display(pd.DataFrame(rows).round(1))
print("A secret key + correlation is the whole principle; AudioSeal replaces the fixed key with a neural network trained to survive attacks.")

# %% [markdown]
# ## 2 · AudioSeal on one clip
#
# Mark one utterance with a 16-bit message, then look at three things: the mark itself (marked minus original, amplified), where its energy sits in frequency, and the detector's per-sample output on a clip where only the middle part is marked.

# %%
x = A.load(marked_set.path.iloc[0])
msg = rng.integers(0, 2, 16)
xm = W.embed(x, msg)
mark = xm - x
share, p, b = W.detect(xm)
print(f"mark SNR {W.snr_db(x, xm):.1f} dB (quieter than the speech by that much); detector: {share:.0%} of samples marked, {int((b == msg).sum())}/16 bits correct")
fig, axs = plt.subplots(1, 2, figsize=(14, 3.2))
t = np.arange(len(x)) / W.SR
axs[0].plot(t, x, color=REAL_C, lw=0.5, label="speech"); axs[0].plot(t, mark * 20, color=FAKE_C, lw=0.5, alpha=0.8, label="mark × 20")
axs[0].set(xlabel="seconds", title="the mark follows the speech's loudness"); axs[0].legend(fontsize=8)
f = np.fft.rfftfreq(len(x), 1 / W.SR)
for v, c, n in [(x, REAL_C, "speech"), (mark, FAKE_C, "mark")]:
    spec = 20 * np.log10(np.abs(np.fft.rfft(v)) + 1e-9)
    axs[1].plot(f, np.convolve(spec, np.ones(200) / 200, "same"), color=c, label=n)
axs[1].set(xlabel="Hz", ylabel="dB", title="spectrum (smoothed)"); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
display(Audio(x, rate=W.SR)); display(Audio(xm, rate=W.SR))

# %%
# Splice: an unmarked utterance with 1.5 s of marked speech pasted into the middle.
host2 = A.load(unmarked_set.path.iloc[0])
piece = W.embed(A.load(marked_set.path.iloc[1]), msg)[: int(1.5 * W.SR)]
mid = len(host2) // 2
spliced = np.concatenate([host2[:mid], piece, host2[mid:]]).astype(np.float32)
_, p2, _ = W.detect(spliced)
fig, ax = plt.subplots(figsize=(14, 3))
t2 = np.arange(len(spliced)) / W.SR
ax.plot(t2, spliced / np.abs(spliced).max(), color="#a0aec0", lw=0.4, label="audio")
ax.plot(t2, p2, color=FAKE_C, lw=1.2, label="detector P(marked) per sample")
ax.axvspan(mid / W.SR, (mid + len(piece)) / W.SR, color="#fefcbf", alpha=0.6, label="pasted marked speech")
ax.set(xlabel="seconds", title="localisation: the detector marks the pasted 1.5 s, not the rest"); ax.legend(fontsize=8, loc="upper right")
plt.tight_layout(); plt.show()
inside = p2[mid:mid + len(piece)].mean(); outside = np.r_[p2[:mid], p2[mid + len(piece):]].mean()
print(f"mean P(marked): inside the pasted part {inside:.2f}, outside {outside:.2f}")

# %% [markdown]
# ## 3 · False alarms
#
# A watermark detector is only useful if it almost never fires on audio that was never marked.
# The decision rule used throughout: **a clip is "marked" if more than half of its samples have P(marked) > 0.5** (AudioSeal's default threshold).
# We count false alarms on bona fide speech and on synthetic speech from 13 unrelated TTS/VC systems, with an exact (Clopper-Pearson) 95% interval.
# With *n* clean clips and zero false alarms, the honest claim is "below about 3/*n*", not zero.


# %%
def clopper_pearson(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


fa, clean_shares = [], []
for name, df in [("bona fide (VCTK)", fpr_set), ("synthetic, 13 TTS/VC systems", spoof)]:
    shares = np.array([W.detect(A.load(pth))[0] for pth in tqdm(df.path, desc=name)])
    clean_shares.append(shares)
    k, n = int((shares > 0.5).sum()), len(shares)
    lo, hi = clopper_pearson(k, n)
    fa.append({"unmarked audio": name, "clips": n, "called marked": k, "rate": k / n, "95% CI low": lo, "95% CI high": hi,
               "max share of marked samples": shares.max()})
fa = pd.DataFrame(fa)
display(fa.round(4))
T_CAL = float(np.concatenate(clean_shares).max())
print(f"calibrated threshold = the largest marked share on any clean clip: {T_CAL:.4f} (the default rule is 0.5)")

# %% [markdown]
# ## 4 · The attack lab
#
# Every attack is applied to **150 marked and 150 unmarked** clips. For each attack we report:
# * **detected**: share of marked clips still called marked at the default rule (more than half the samples marked);
# * **detected, calibrated**: the same at the calibrated threshold from section 3 (the largest share seen on clean audio), i.e. the most sensitive rule that raised no false alarm on clean speech;
# * **false alarms**: share of *attacked unmarked* clips called marked (an attack must not create marks either);
# * **AUC** of the marked-sample share, marked vs unmarked (does any threshold still work?);
# * **bit accuracy** of the 16-bit message on marked clips (16/16 needed to identify the generator);
# * **quality**: log-mel spectral distance to the marked clip in dB (phase-blind; 0 = identical spectrum) and waveform SNR. Waveform SNR punishes a neural codec that rebuilds the phase while sounding the same, so the mel distance is the main quality axis.

# %%
ATTACKS = {
    "none": lambda y, r: y,
    "MP3 64 kbps": lambda y, r: W.mp3(y, 64), "MP3 32 kbps": lambda y, r: W.mp3(y, 32), "MP3 16 kbps": lambda y, r: W.mp3(y, 16),
    "AAC 32 kbps": lambda y, r: W.aac(y, 32),
    "Opus 32 kbps": lambda y, r: W.opus(y, 32), "Opus 16 kbps": lambda y, r: W.opus(y, 16), "Opus 8 kbps": lambda y, r: W.opus(y, 8),
    "phone line (8 kHz mu-law)": lambda y, r: W.phone(y),
    "low-pass 4 kHz": lambda y, r: W.lowpass(y, 4000), "low-pass 2 kHz": lambda y, r: W.lowpass(y, 2000),
    "noise 30 dB SNR": lambda y, r: W.noise(y, 30, r), "noise 20 dB SNR": lambda y, r: W.noise(y, 20, r), "noise 10 dB SNR": lambda y, r: W.noise(y, 10, r),
    "speed x0.9": lambda y, r: W.speed(y, 0.9), "speed x1.1": lambda y, r: W.speed(y, 1.1),
    "crop to 1 s": lambda y, r: y[len(y) // 2 - W.SR // 2: len(y) // 2 + W.SR // 2],
    "EnCodec 6 kbps (neural codec)": lambda y, r: W.encodec(y, 6), "EnCodec 3 kbps": lambda y, r: W.encodec(y, 3),
    "EnCodec 1.5 kbps": lambda y, r: W.encodec(y, 1.5),
}
FAMILY = {"none": "none", "noise": "noise", "speed": "time", "crop": "time", "EnCodec": "neural codec", "low-pass": "filter",
          "phone": "classical codec", "MP3": "classical codec", "AAC": "classical codec", "Opus": "classical codec"}


def family(a):
    return next(v for k, v in FAMILY.items() if a.startswith(k))


cache = OUT / f"attack_lab_{N_ATTACK}.csv"
if cache.exists():
    lab = pd.read_csv(cache)
else:
    msgs = rng.integers(0, 2, (N_ATTACK, 16))
    marked_audio = [W.embed(A.load(pth), m) for pth, m in tqdm(zip(marked_set.path, msgs), total=N_ATTACK, desc="embedding")]
    clean_audio = [A.load(pth) for pth in unmarked_set.path]
    rows = []
    for name, fn in tqdm(ATTACKS.items(), desc="attacks"):
        r = np.random.default_rng(1)
        for i, (xm_, m) in enumerate(zip(marked_audio, msgs)):
            y = fn(xm_, r)
            share, _, bb = W.detect(y)
            ref = xm_ if not name.startswith("crop") else xm_[len(xm_) // 2 - W.SR // 2: len(xm_) // 2 + W.SR // 2]
            rows.append({"attack": name, "clip": i, "marked": 1, "share": share, "bits_ok": int((bb == m).sum()),
                         "mel_db": W.mel_distance(ref, y), "snr_db": W.snr_db(ref, y) if not name.startswith("speed") else np.nan})
        for i, xc in enumerate(clean_audio):
            share, _, _ = W.detect(fn(xc, r))
            rows.append({"attack": name, "clip": i, "marked": 0, "share": share})
    lab = pd.DataFrame(rows); lab.to_csv(cache, index=False)

summary = []
for name in ATTACKS:
    g = lab[lab.attack == name]; m, u = g[g.marked == 1], g[g.marked == 0]
    summary.append({"attack": name, "family": family(name), "detected": (m.share > 0.5).mean(), "false alarms": (u.share > 0.5).mean(),
                    "detected, calibrated": (m.share > T_CAL).mean(), "false alarms, calibrated": (u.share > T_CAL).mean(),
                    "AUC": ST.auc(g.marked, g.share), "bits 16/16": (m.bits_ok == 16).mean(), "mean bits ok": m.bits_ok.mean(),
                    "mel distance dB": m.mel_db.median(), "SNR dB": m.snr_db.median()})
S = pd.DataFrame(summary).set_index("attack")
display(S.round(3))

# %%
COL = {"none": "#2d3748", "classical codec": "#2b6cb0", "filter": "#805ad5", "noise": "#c53030", "time": "#dd6b20", "neural codec": "#2f855a"}
fig, ax = plt.subplots(figsize=(10, 5.5))
for a, r in S.iterrows():
    ax.scatter(r["mel distance dB"], r["detected"], s=70, color=COL[r.family], zorder=3)
    ax.annotate(a, (r["mel distance dB"], r["detected"]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
for fam, c in COL.items():
    ax.scatter([], [], color=c, label=fam)
ax.axhline(0.5, ls=":", c="grey")
ax.set(xlabel="damage to the audio: median log-mel distance to the marked clip (dB, lower = closer)",
       ylabel="share of marked clips still detected", title="what each attack costs, and what it removes",
       ylim=(-0.05, 1.05))
ax.legend(fontsize=8, loc="lower left"); plt.tight_layout(); plt.savefig(OUT / "attack_map.png", dpi=120); plt.show()

# %% [markdown]
# **How to read the map.** Top left: cheap attacks that fail (the mark survives, the audio is barely changed). Bottom right: attacks that remove the mark by wrecking the audio, which is no victory for the attacker.
# **Bottom left is the danger zone:** the mark is gone and the audio is about as close to the original as after a phone call.

# %% [markdown]
# ## 5 · What this says
#
# Computed from the tables above.

# %%
phone_mel = S.loc["phone line (8 kHz mu-law)", "mel distance dB"]
print(f"false alarms: {fa.iloc[0]['called marked']}/{fa.iloc[0]['clips']} bona fide (95% CI up to {fa.iloc[0]['95% CI high']:.2%}), "
      f"{fa.iloc[1]['called marked']}/{fa.iloc[1]['clips']} synthetic (CI up to {fa.iloc[1]['95% CI high']:.2%})")
print(f"localisation: mean P(marked) {inside:.2f} inside the pasted part, {outside:.2f} outside")
for fam in ["classical codec", "filter", "noise", "time", "neural codec"]:
    g = S[S.family == fam]
    print(f"{fam:16s} detected {g.detected.min():.0%}-{g.detected.max():.0%} (calibrated {g['detected, calibrated'].min():.0%}-{g['detected, calibrated'].max():.0%})   mel distance {g['mel distance dB'].min():.1f}-{g['mel distance dB'].max():.1f} dB")
# An attack "wins" against a rule if marked clips are mostly missed OR unmarked clips are often called marked.
S["defeats default rule"] = (S.detected < 0.5) | (S["false alarms"] > 0.1)
S["defeats calibrated rule"] = (S["detected, calibrated"] < 0.5) | (S["false alarms, calibrated"] > 0.1)
S["destroys the message"] = S["bits 16/16"] < 0.5
cheap = S["mel distance dB"] <= phone_mel
display(S.loc[cheap, ["family", "mel distance dB", "AUC", "defeats default rule", "defeats calibrated rule", "destroys the message"]].round(3))
for col in ["defeats default rule", "defeats calibrated rule", "destroys the message"]:
    print(f"{col}, at no more audio damage than a phone line ({phone_mel:.1f} dB): {list(S.index[cheap & S[col]]) or 'none'}")

# %% [markdown]
# ## Lessons
#
# 1. **A watermark answers a different question.** It proves who signed; it cannot say anything about audio from a generator that does not sign.
# 2. **Robustness is a map, not a number.** Report detection against audio damage for each attack family; one "robust to MP3" sentence hides the rest.
# 3. **The threshold is part of the watermark.** Speed changes and noise defeat the default rule but leave a perfect AUC: a threshold calibrated on clean audio recovers them. A neural codec breaks the calibrated rule the other way, by making clean audio look faintly marked (false alarms), so a threshold must be calibrated on audio that went through the same channel.
# 4. **Presence and message are different guarantees.** The neural codec leaves the mark detectable (AUC 0.95-0.98 at 3-6 kbps) but destroys the 16-bit message every time: you may learn that some AudioSeal generator was involved, not which one.
# 5. **Measure quality with the right ruler.** Waveform SNR calls a neural codec destructive because it rebuilds phase; a spectral distance shows how close it really sounds.
# 6. **False alarms need a confidence interval.** Zero alarms in 2,000 clips means "below about 0.15%", not "never".
# 7. **Localisation is the underrated feature.** Per-sample scores find a pasted generated sentence inside a real recording, which a clip-level detector cannot.
#
# ## Caveats
#
# * One AudioSeal checkpoint (16-bit base). Newer watermarks are trained against neural-codec attacks; this measures the open 2024 release.
# * Log-mel distance is a proxy for what a listener hears, not a listening test; listen to the examples in section 2.
# * VCTK read speech, 16 kHz; music, noisy calls and other languages were not tested.
# * The calibrated threshold is the maximum over our clean clips; on more or different clean audio it would rise a little, and so would the false-alarm rate it implies.
# * "crop to 1 s" has mel distance 0: the kept second is unchanged audio, only shorter.
