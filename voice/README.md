# Voice deepfakes

How much of a voice-deepfake benchmark is about the voices, and how much is about how the files were cut?

## Notebooks

| notebook | what it teaches | runs |
|---|---|---|
| [`01_silence_shortcut`](notebooks/01_silence_shortcut.ipynb) | ASVspoof 2019 LA: a detector that never hears a word, built from leading silence, trailing silence and duration; LFCC with and without the silence; which attacks the shortcut covers | CPU, about 15 min (features 3 min) |
| [`02_replay_vs_synthetic`](notebooks/02_replay_vs_synthetic.ipynb) | ASVspoof 2019 PA (replayed speech in simulated rooms): half the files "do not open" and why, the silence shortcut re-measured, the 3x3 replay-attack grid, transfer between synthetic and replayed spoofs | CPU, about 20 min (features about 10 min) |
| [`03_audioseal_attack_lab`](notebooks/03_audioseal_attack_lab.ipynb) | watermarking instead of detection: a 16-bit toy, Meta's AudioSeal (per-sample localisation), false alarms with exact intervals, 19 attacks mapped against audio damage, presence vs message | CPU, about 45 min (attack table cached) |
| [`04_audio_laundering`](notebooks/04_audio_laundering.ipynb) | twelve channels (MP3, AAC, Opus, phone, low-pass, noise, EnCodec) on three detectors trained on clean audio: EER, false alarms and misses at the clean threshold, and an attacker who pads only the fakes with silence | CPU, about 40 min (cached after the first run) |
| [`05_in_the_wild`](notebooks/05_in_the_wild.ipynb) | reproduction of Müller et al. (Interspeech 2022): the voice 01 detectors, trained on ASVspoof 2019 LA, scored on In-the-Wild (online fakes of public figures); the silence shortcut there; the same features trained in the wild, speaker-disjoint | CPU, about 5 min (features cached after the first run, ~1 min) |
| [`06_wavefake`](notebooks/06_wavefake.ipynb) | WaveFake (Frank & Schönherr 2021): 2,000 LJSpeech sentences, real and re-voiced by seven vocoders; silence per pair, the ASVspoof detectors per vocoder, leave one vocoder out split by sentence | CPU, about 2 min (first run caches features) |

## Data

ASVspoof 2019 LA (Edinburgh DataShare, ODC-By; 7.64 GB): 121,461 FLAC files.
Train and dev use attacks A01-A06 and 20 speakers each; eval uses attacks A07-A19 (A16 = A04, A19 = A06) and 67 other speakers. 90% of every partition is spoofed.
Download: `curl -L -o data/asvspoof/LA.zip https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content`, then extract into `data/asvspoof/`.

In-the-Wild (Müller et al. 2022, Fraunhofer AISEC, public, no form; 8.16 GB zip, 31,779 WAV files, 16 kHz mono; voice 05): `curl -L -o data/in_the_wild/release_in_the_wild.zip https://owncloud.fraunhofer.de/index.php/s/JZgXh0JEAF0elxa/download`, then unzip in `data/in_the_wild/`.

WaveFake (Zenodo 5642694, CC BY-SA 4.0, no form; 28.92 GB zip; voice 06) and LJSpeech 1.1 (public domain, 2.75 GB): `curl -L -o data/wavefake/generated_audio.zip 'https://zenodo.org/records/5642694/files/generated_audio.zip?download=1'` and `curl -L -o data/ljspeech/LJSpeech-1.1.tar.bz2 https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2`. Voice 06 uses 2,000 sentences (`data/wavefake/subset_ids.txt`, every sixth LJSpeech file) and extracts only their copies; file names differ per vocoder (`_gen.wav`, `_generated.wav` for HiFi-GAN, plain `.wav` for WaveGlow).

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

## Results (notebook 02, run 2026-11-21)

ASVspoof 2019 PA: 218,430 files; every file passes through one of 27 simulated rooms; spoofs are recordings of the talker replayed by a loudspeaker.
Attack code = (attacker-to-talker distance A 10-50 cm / B 50-100 cm / C > 100 cm, replay device quality A perfect / B high / C low), from `README.PA.txt`.

**Half the files do not open, and not at random.** libsndfile 1.2.2 and `flac` 1.5.0 reject 49% of PA files ("lost sync"). ffmpeg decodes them, and its output matches the MD5 stored in each FLAC header bit for bit, so the data are intact. On a 2,000-file sample, libsndfile could read 61.6% of bona fide files but only 49.4% of spoofs: dropping the failures would have changed the class balance. `pvd.audio.load` falls back to ffmpeg and raises unless the MD5 matches.

| detector, trained on PA train, scored on PA eval | EER | AUC [95% CI] |
|---|---|---|
| silence + duration | 36.0% | 0.682 [0.63, 0.73] |
| LFCC, raw audio | **14.2%** | 0.932 [0.91, 0.95] |
| LFCC, silence trimmed | 28.2% | 0.785 [0.75, 0.81] |

* **The shortcut moves.** Leading silence, worth AUC 0.88 in LA, is worth nothing in PA (0.505): both classes start in the same simulated room. Trailing silence still carries 0.677, and trimming the silence doubles the LFCC error (14.2% to 28.2%): the reverberation tail at the end of each file holds much of the evidence.
* **Device quality decides, distance does not.** EER by attack, LFCC raw:

  | attacker distance \ device | A perfect | B high | C low |
  |---|---|---|---|
  | A 10-50 cm | 18.5% | 11.1% | 10.5% |
  | B 50-100 cm | 19.1% | 11.0% | 10.3% |
  | C > 100 cm | 19.9% | 11.1% | 10.8% |

  A perfect loudspeaker is the hard case at every distance; the attacker's distance changes EER by at most 1.4 points.

**Transfer between the two kinds of spoof** (LFCC raw, logistic regression):

| trained on | scored on LA eval (synthetic) | scored on PA eval (replay) |
|---|---|---|
| LA (synthetic) | EER 17.1%, AUC 0.911 | EER 52.3%, AUC **0.462** |
| PA (replay) | EER 41.1%, AUC 0.627 | EER 14.2%, AUC 0.932 |
| LA + PA together | EER 35.3%, AUC 0.707 | EER 20.5%, AUC 0.872 |

* **A synthetic-speech detector is blind to replay:** AUC 0.462 [0.42, 0.51], at or slightly below chance. The reverse direction keeps a little (0.627).
* **Training on both hurts both** with this simple model: LA drops from 0.911 to 0.707, PA from 0.932 to 0.872. HYPOTHESIS: one linear boundary cannot hold two different ideas of "spoof"; a stronger model may not pay this price, untested here. ASVspoof 2019 scored LA and PA as separate tasks.

Caveats: PA 2019 rooms and replays are simulated; logistic regression on LFCC statistics is a weak front end; per-attack EERs have no CI.

## Results (notebook 03, AudioSeal attack lab, run 2026-11-21)

150 marked and 150 unmarked VCTK utterances per attack; AudioSeal 16-bit base model (MIT), checkpoints loaded with a restricted unpickler.
Audio damage = median log-mel distance to the marked clip (phase-blind; a phone line is 3.6 dB).

* **No false alarms on clean speech:** 0 of 2,000 bona fide clips (95% CI up to 0.18%) and 0 of 500 synthetic clips from 13 unrelated TTS/VC systems.
* **Localisation works:** 1.5 s of marked speech pasted into an unmarked recording: mean P(marked) 0.82 inside, 0.01 outside.
* **Classical channels do nothing to it:** MP3 down to 16 kbps, AAC, Opus 16-32 kbps, the phone line, low-pass 4 kHz: detected 100%, message intact 99-100%.

| attack (damage) | mark present? AUC | default rule (share > 0.5) | calibrated rule (share > 0.026) | 16-bit message intact |
|---|---|---|---|---|
| speed x0.9 / x1.1 (2.5 dB) | 1.000 | **missed** (0-1% detected) | 100% detected | 98-100% |
| crop to 1 s (0 dB) | 0.877 | 41% detected | 71% detected | **3%** |
| EnCodec 6 kbps, neural codec (3.1 dB) | 0.982 | 87% detected | **65% false alarms** | **0%** |
| EnCodec 3 kbps (3.6 dB) | 0.952 | 56% detected | **71% false alarms** | **0%** |
| EnCodec 1.5 kbps (4.2 dB) | 0.733 | 13% detected | 74% false alarms | 0% |
| noise 20 dB SNR (16 dB) | 1.000 | 0% detected | 99% detected | 5% |

* **The default threshold is the weak point, not the mark.** Speed changes hide the mark from the default rule, yet AUC stays 1.000 and the message survives; a threshold calibrated on clean audio finds every clip.
* **A neural codec is the cheap attack.** At less damage than a phone line it destroys the message every time (you can no longer tell *which* generator signed), and it makes clean speech look faintly marked, so a threshold calibrated on clean audio raises 65-74% false alarms. A threshold would have to be calibrated on audio that went through the same codec.
* **"No mark" proves nothing.** Unsigned generators, neural-codec round trips and cropping all end with no readable signature.

Caveats: one AudioSeal checkpoint (2024 base); newer watermarks train against neural codecs. Log-mel distance is a proxy, not a listening test. Read speech at 16 kHz only.

## Measured in notebook 04 (audio laundering, 2,000 LA eval files, 2026-11-21)

* **Band-limiting channels destroy the LFCC detector:** after MP3 64 all 2,000 files score exactly 1.0; phone EER 0.546, MP3 24 0.432 (clean 0.158).
* **Voice-note and neural codecs keep the ranking, break the threshold:** Opus 12 / EnCodec: EER 0.16-0.19, but 97-100% of real callers flagged at the clean threshold. AAC 32 is nearly harmless.
* **Silence ignores codecs, dies in noise:** EER 0.15 after every codec, 0.500 with 20 dB white noise (every real file flagged).
* **Padding only the fakes with 0.5 s of silence:** silence detector misses 100% of fakes; LFCC raw 0.158 -> 0.282; LFCC trimmed unchanged (0.248 -> 0.250).

## Measured in notebook 05 (In-the-Wild, 31,779 files, 54 speakers, 2026-11-22)

* **The silence shortcut reverses:** leading silence, real vs fake median 0.74 vs 0.04 s on LA eval, 0.00 vs 0.23 s in the wild.
* **Trained on LA, tested in the wild:** EER silence 0.273 -> 0.439, LFCC raw 0.171 -> 0.575, LFCC trimmed 0.265 -> 0.500.
* **Trained in the wild, other speakers:** LFCC raw EER 0.072, trimmed 0.067 (AUC 0.97); possibly helped by shared recording sources within a speaker's fakes (not checked).

## Measured in notebook 06 (WaveFake, 2,000 sentences x 8 versions, 2026-11-22)

* **Leading silence carries no information:** a copy's leading silence equals its original's (median difference 0.00 s); the ASVspoof silence detector is at chance (EER 0.497-0.503).
* **ASVspoof-trained LFCC:** EER 0.303-0.491 per vocoder (LA eval: 0.171); multi-band MelGAN at chance.
* **Trained on WaveFake, leave one vocoder out:** LFCC EER 0.005-0.065 on the unseen vocoder (seen: 0.005-0.058). One reader only.
