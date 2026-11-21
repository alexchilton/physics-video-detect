# Voice deepfakes

How much of a voice-deepfake benchmark is about the voices, and how much is about how the files were cut?

## Notebooks

| notebook | what it teaches | runs |
|---|---|---|
| [`01_silence_shortcut`](notebooks/01_silence_shortcut.ipynb) | ASVspoof 2019 LA: a detector that never hears a word, built from leading silence, trailing silence and duration; LFCC with and without the silence; which attacks the shortcut covers | CPU, about 15 min (features 3 min) |
| `02` (planned) | ASVspoof 2019 PA (replayed speech, same VCTK speakers): does the silence shortcut exist there too, and does an LA detector transfer to replay? | CPU |

## Data

ASVspoof 2019 LA (Edinburgh DataShare, ODC-By; 7.64 GB): 121,461 FLAC files.
Train and dev use attacks A01-A06 and 20 speakers each; eval uses attacks A07-A19 (A16 = A04, A19 = A06) and 67 other speakers. 90% of every partition is spoofed.
Download: `curl -L -o data/asvspoof/LA.zip https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content`, then extract into `data/asvspoof/`.

## Results (notebook 01, run 2026-11-21)

All detectors are trained on **train** (A01-A06) and scored on **eval** (A07-A19, unseen speakers).
EER = equal error rate (50% = chance). AUC with 95% CI from a bootstrap over eval speakers.

| detector | eval EER | eval AUC [95% CI] |
|---|---|---|
| leading silence only (one number per file, −40 dB) | **16.1%** | 0.882 [0.862, 0.899] |
| silence + duration, −30 dB | 18.5% | 0.868 [0.848, 0.885] |
| silence + duration, −40 dB | 27.3% | 0.781 [0.745, 0.814] |
| silence + duration, −50 dB | 43.1% | 0.570 [0.523, 0.617] |
| LFCC, raw audio | 17.1% | 0.911 [0.886, 0.932] |
| LFCC, silence trimmed | 26.5% | 0.812 [0.772, 0.849] |
| LFCC trimmed + silence numbers | 20.0% | 0.885 [0.857, 0.910] |

* **One number almost matches the baseline front end.** Leading silence alone reaches 16.1% EER; LFCC on raw audio reaches 17.1%. Spoofed files have *less* leading silence.
* **Trimming costs LFCC 9.4 EER points** (17.1% to 26.5%). That much of its skill was the silence, not the voice.
* **The shortcut is stronger on eval than on train:** leading-silence AUC 0.69 on train, 0.89 on eval. The unseen attacks are cut even more differently from the real files.
* **The threshold matters:** at −50 dB the silence signal mostly disappears (AUC 0.57), so the shortcut is in the quiet-but-not-silent part of the recording.
* **Voice conversion hides it better, as predicted.** Silence-detector EER by attack type: TTS 26.2%, TTS+VC 18.2%, VC 40.1%. A converted voice keeps the source recording's silence.

Caveats: logistic regression on LFCC statistics is much weaker than the published networks; it is used so that raw vs trimmed is the only difference.
Per-attack EERs have no CI. One seed.

## Literature

Müller et al. 2021, "Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?" first reported the silence shortcut; this notebook reproduces it from scratch.
