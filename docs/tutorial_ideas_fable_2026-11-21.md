# Tutorial ideas for the deepfake-detection teaching repo, 2026-11-21

Author: Fable (proposal only; nothing was trained or run on the GPU).
Read first: `README.md`, `docs/ideas.md`, `docs/review_fable_2026-11-21.md`, `dfdc/README.md`, `dfdc/docs/winners.md` (first 120 lines), `notebooks/src/01_optical_flow_physics.py` (header).
All dataset facts marked VERIFIED were read on 2026-11-21 from the page named in "Sources" (Zenodo API, Hugging Face API, GitHub README, Kaggle CLI on this Mac).
Facts I did not check today are marked **UNVERIFIED**.
Every compute figure is an **ESTIMATE**: no timing was measured for these ideas.
The only measured timings I rely on are the repo's own (README: RAFT 0.32 s per frame pair, V-JEPA 2 ViT-g about 1.6 s per window on the M4 Pro).

## What the repo already covers, so these ideas do not repeat it

- Non-face AI video: optical-flow physics, V-JEPA 2 surprise, DINOv2 and V-JEPA probes, ReStraV, Grad-CAM, leave-one-generator-out, nuisance baselines.
- Face swap video: the DFDC winners, landmark blackout, aggregation rules, a header-field leak, the winner's model on generated people.
- Not covered at all: voice, audio-visual sync, still images, watermarks and provenance, attacks on detectors, the money and threat model, human performance.

## House rules every idea below follows

- Toy with a known answer first, one diagram per section, then real data.
- Grouped splits: by speaker, by identity, by source video, by prompt.
- An unseen-generator test, reported per generator, never as a bootstrap over 3 generators (review P1).
- A nuisance baseline in every results table: the cheapest format features that could carry the label.
- No deceptive media of real people is created: synthetic samples use stock synthetic voices, consented corpora, or the owner's own face and voice.

## Overall ranking by value per effort

Score 5 = high teaching value for about a day of work on this laptop.
"Std Kaggle" says whether a standard public Kaggle notebook already does this.

| rank | id | idea | modality | score | laptop compute (ESTIMATE) | std Kaggle |
|---|---|---|---|---|---|---|
| 1 | V1 | The silence shortcut in ASVspoof 2019 | voice | 5 | CPU, minutes after a 7.1 GB download | no |
| 2 | I1 | Fake or JPEG: the format leak in GenImage | image | 5 | CPU plus MPS, under 30 min | no |
| 3 | W1 | AudioSeal attack lab: watermark, then try to wash it out | watermark, audio | 5 | CPU, under 20 min | no |
| 4 | I2 | One CLIP probe, many generators (UnivFD at laptop scale) | image | 4 | MPS, under 30 min | partly |
| 5 | V2 | Three front ends, one honest test: spectrogram CNN, SSL probe, AASIST | voice | 4 | MPS, about 1 h | partly |
| 6 | D1 | Laundering video: what one re-encode does to every detector we have | video | 4 | MPS, about 30 min, data on disk | no |
| 7 | E1 | The detector at the bank: base rates, costs and the threat model | industry | 4 | CPU, seconds | no |
| 8 | D2 | Does a deepfake have a pulse (rPPG) | video | 4 | CPU, minutes | no |
| 9 | W2 | C2PA content credentials by hand | provenance | 4 | CPU, seconds | no |
| 10 | I3 | Spectral fingerprints: what upsampling leaves in the Fourier plane | image | 4 | CPU, minutes after a 12.4 GB download | partly |
| 11 | V3 | Build a fake-voice zoo with open TTS and hold one model out | voice | 4 | CPU plus MPS, about 1 h | no |
| 12 | D3 | Lip-sync mismatch from scratch | video, audio | 4 | CPU plus MPS, about 1 h | no |
| 13 | I4 | Reconstruction error and matched fakes (AEROBLADE, aligned datasets) | image | 4 | MPS, about 1 h | no |
| 14 | E2 | You against the machine: a blind test on yourself | human | 4 | none (your time: 30 min) | no |
| 15 | I5 | Which model made it: generator attribution and the unknown class | image | 4 | MPS, under 30 min (reuses I2 features) | no |
| 16 | V4 | Vocoder-matched fakes: WaveFake against its own originals | voice | 4 | MPS, about 45 min | partly |
| 17 | V5 | Laundering audio: phone codecs, MP3 and Opus | voice | 3 | CPU, about 20 min (reuses V2) | no |
| 18 | D4 | Swap, reenactment, fully generated: the cross-manipulation matrix | video | 3 | MPS, about 1 h; data needs a form | yes |
| 19 | W3 | Image watermark lab: DWT-DCT, Watermark Anything, Stable Signature, Tree-Ring | watermark, image | 3 | CPU for two, MPS or GPU for two | no |
| 20 | I6 | Where was it edited: inpainting localisation | image | 3 | MPS, about 1 h | no |
| 21 | E3 | Attack the detector: adversarial noise and transfer | robustness | 3 | MPS, minutes | partly |
| 22 | D5 | Reality check on Deepfake-Eval-2024 | video, audio, image | 3 | MPS, about 1 h; manual gate | no |
| 23 | I7 | CIFAKE in ten minutes, then find its leak | image | 3 | CPU, 10 min | yes |
| 24 | D6 | DeepfakeBench as a harness | video | 2 | needs CUDA in practice | no |

Of the 24, 17 are marked "no", 5 "partly" and 2 "yes"; I did not search Kaggle notebooks for each one, so that column is my judgement.

---

# Part A. Voice and speech (5 ideas)

## V1. The silence shortcut in ASVspoof 2019 (score 5)

**Hook.**
The most used benchmark in voice anti-spoofing can be beaten by measuring how long the file is silent before the first word.
Müller et al. 2021 report that the duration of the leading silence alone gives up to 85% accuracy and 15.1% EER, and that trimming silence raises the EER of established models from 3.6% to 15.5%.
It is the audio twin of this repo's `native_fps` leak (AUC 0.000) and of the DFDC `display_aspect_ratio` leak.

**Core lesson.**
Before any model, ask what the cheapest number is that separates the classes, and measure it.

**Toy opener.**
Take one sentence and make two copies: one with 0.4 s of leading silence, one with none.
Train a "detector" on 20 such pairs and show that it is a silence meter.
Diagram: waveform with the energy threshold and the two silence spans marked.

**Real data.**
ASVspoof 2019 LA: https://datashare.ed.ac.uk/handle/10283/3336, `LA.zip` 7.12 GB, direct download links on the page (VERIFIED).
Licence: Open Data Commons Attribution (ODC-By) per the database paper and the Kaggle mirror's licence tag; the DataShare page itself only lists a `LICENSE_text.txt` that I did not open (licence name VERIFIED from secondary sources only).
Kaggle mirror with LA and PA: `awsaf49/asvpoof-2019-dataset`, 25.3 GB, tagged ODC-By (VERIFIED by `kaggle datasets list` and `metadata`).

**Methods and the honest baseline.**
Three numbers per file: leading silence, trailing silence, total duration.
Logistic regression on those three, split by the official train/dev/eval speaker partitions, AUC and EER per attack id A07 to A19.
Then a small LFCC logistic regression or CNN, trained twice: raw files and silence-trimmed files.
Report the nuisance row beside the model row for each of the 13 eval attacks.

**Compute.**
ESTIMATE: silence features for 120k files in a few minutes on CPU; small LFCC model under 20 minutes.

**Expected surprise or pitfall.**
HYPOTHESIS: silence separates TTS attacks much better than voice-conversion attacks, because VC inherits the source recording's silence.
Pitfall: trimming with a fixed energy threshold can itself differ between classes; show the threshold on both.

## V2. Three front ends, one honest test (score 4)

**Hook.**
The field moved from hand-built spectral features (LFCC), to raw-waveform graph networks (AASIST), to linear probes on self-supervised speech models (wav2vec 2.0 XLS-R, WavLM).
All of them score near-perfect on the benchmark they were trained on.
The interesting number is what happens on audio found on the internet.

**Core lesson.**
Same lesson as DFDC lesson 7 ("a familiar test set flatters"), measured for voice.

**Toy opener.**
One real sentence and one TTS sentence, shown as waveform, log-mel spectrogram and the layer-by-layer norm of wav2vec2 features.
Diagram: the three pipelines side by side.

**Real data.**
Train: ASVspoof 2019 LA (see V1), a subset of about 5,000 files grouped by speaker.
Unseen test: In-the-Wild, https://huggingface.co/datasets/mueller91/In-The-Wild, one file `release_in_the_wild.zip`, repository storage 8.16 GB, not gated, 37.9 h (20.7 h real, 17.2 h fake), 58 public figures (VERIFIED via HF API and card).
Licence conflict: the HF metadata says `cc-by-sa-4.0`, the project page https://deepfake-total.com/in_the_wild says CC BY-NC 4.0; treat it as non-commercial until checked (**UNVERIFIED** which one is right).
In-the-Wild holds fakes of real public figures made by third parties; use it for scoring only and do not put its clips in the README gallery.
Larger option, not for this laptop: ASVspoof 5, https://zenodo.org/records/14498691, 142.3 GB in 18 tar files, ODC-By, open (VERIFIED).

**Methods and the honest baseline.**
(a) LFCC plus logistic regression; (b) small log-mel CNN; (c) frozen wav2vec2 XLS-R 300M or WavLM-base mean-pooled features plus logistic regression, per layer; (d) pretrained AASIST weights if the checkpoint loads on MPS (**UNVERIFIED**).
Nuisance row: duration, leading and trailing silence, RMS loudness, spectral bandwidth (the 4 kHz / 8 kHz cut-off), sample rate before resampling, codec of the source file.
Split In-the-Wild by speaker for any threshold tuning; report AUC and EER with a speaker-cluster bootstrap (58 clusters is enough, unlike 3 generators).

**Compute.**
ESTIMATE: SSL feature extraction for 10,000 four-second clips in 20 to 40 minutes on MPS; everything else minutes on CPU.

**Expected surprise or pitfall.**
HYPOTHESIS: the SSL probe drops least on In-the-Wild, and which transformer layer is used matters more than the classifier.
Pitfall: In-the-Wild real and fake clips of one speaker come from different videos, so "recording channel" is confounded with the label; the nuisance row will show how much.

## V3. Build a fake-voice zoo with open TTS and hold one model out (score 4)

**Hook.**
You can hear every fake you train on, because you made it: the same sentence spoken by five open text-to-speech models.
It is the voice version of the repo's open item "matched fakes": text and length are fixed, only the generator changes.

**Core lesson.**
Leave-one-generator-out for voice, with content held constant, and with enough generators to say something.

**Toy opener.**
One sentence, five models, five spectrograms in a row with a play button under each.
Diagram: text to acoustic model to vocoder to waveform, with the place each model family differs.

**Real data.**
Real speech and transcripts: LJSpeech, https://keithito.com/LJ-Speech-Dataset/, 2.6 GB, 13,100 clips, about 24 h, 22,050 Hz, public domain (VERIFIED).
LJSpeech is one speaker; for a multi-speaker real side use LibriSpeech dev-clean (CC BY 4.0 from memory, **UNVERIFIED** today).
Generators with stock synthetic voices only: Kokoro-82M, Apache-2.0, not gated (VERIFIED via HF API); Piper and other open models, licences **UNVERIFIED** today, check each before use.
No voice cloning of any real person is needed or proposed.
Unseen-generator test: MLAAD v9, https://huggingface.co/datasets/mueller91/MLAAD, CC BY-NC 4.0, gated with automatic approval, more than 175 TTS models, more than 50 languages, more than 1,000 h, folder per language and model so a few models can be pulled alone (VERIFIED); total size not stated (**UNVERIFIED**).

**Methods and the honest baseline.**
Generate 200 sentences per model, all resampled once to 16 kHz with one resampler.
Hold out one model at a time; then test on 5 MLAAD models never seen.
Nuisance row: native sample rate, duration per character (speaking rate), loudness, silence spans, high-band energy above 7 kHz.
Per-generator AUC with a sentence-level bootstrap.

**Compute.**
ESTIMATE: Kokoro generates faster than real time on CPU; 1,000 short sentences per model in 10 to 20 minutes; features as in V2.

**Expected surprise or pitfall.**
HYPOTHESIS: native sample rate (22.05 or 24 kHz against 16 kHz) is a perfect leak until everything is resampled, and resampling leaves its own trace.
Pitfall: real clips have room noise and the fakes are studio-clean, so the detector may learn "noise floor"; add the noise floor as a nuisance feature.

## V4. Vocoder-matched fakes: WaveFake against its own originals (score 4)

**Hook.**
WaveFake takes real recordings, turns them into mel spectrograms and back into audio with six neural vocoders.
The words, the speaker and the timing are the original's; only the last synthesis step is fake.
This is the cleanest public matched-pairs set in audio.

**Core lesson.**
With pairs, you can show the artefact itself: subtract the original from the re-vocoded copy, as the DFDC tutorial does with fake-minus-original.

**Toy opener.**
Griffin-Lim: invert a spectrogram without a neural network, listen to the phase errors, and look at the difference spectrogram.
Diagram: waveform to mel to vocoder to waveform, with "the information the mel threw away" marked.

**Real data.**
WaveFake: https://zenodo.org/records/5642694, one file `generated_audio.zip` 28.9 GB, CC BY-SA 4.0, open (VERIFIED).
Contents: 104,885 generated clips, about 175 h, from MelGAN, Parallel WaveGAN, Multi-Band MelGAN, Full-Band MelGAN, HiFi-GAN and WaveGlow, on LJSpeech and JSUT (VERIFIED from the record description).
The originals are not in the zip: LJSpeech is needed (see V3); JSUT licence **UNVERIFIED**.
The zip can be read by HTTP range with the repo's `remotezip` helper to pull 300 clips per vocoder instead of 28.9 GB (HYPOTHESIS: Zenodo serves range requests; not tested).

**Methods and the honest baseline.**
Pair each fake with its original by file name; split by sentence so a pair never straddles train and test.
Leave-one-vocoder-out, plus one arm trained on LJSpeech and tested on JSUT (new speaker and language).
Nuisance row: sample rate, bit depth, peak level, file length difference between the pair in samples.
Paired statistics (sign test per pair), as the review recommends for matched data.

**Compute.**
ESTIMATE: 2,000 pairs, features and probes in about 45 minutes on MPS.

**Expected surprise or pitfall.**
HYPOTHESIS: within-vocoder AUC is near 1.0 and the difference lives above 8 kHz; a 16 kHz resample removes most of it.
Pitfall: one speaker; any claim beyond "this voice" needs the JSUT arm.

## V5. Laundering audio: phone codecs, MP3 and Opus (score 3)

**Hook.**
A voice-clone scam arrives through a phone line or a messaging app, never as a clean 16 kHz WAV.
One pass through an 8 kHz phone codec may be all it takes to blind a detector.

**Core lesson.**
Robustness is part of the result; report AUC as a curve over degradation, not as one number.

**Toy opener.**
One clip at five Opus bitrates with play buttons and spectrograms; the high band disappears step by step.

**Real data.**
Reuses V2 (ASVspoof 2019 LA and In-the-Wild); no new download.

**Methods and the honest baseline.**
Re-encode both classes the same way with ffmpeg: MP3 at 128/64/32 kbps, Opus at 24/12/6 kbps, 8 kHz G.711, added noise at 20/10 dB.
Score the V2 detectors on each; then retrain with those degradations as augmentation and score again.
Baseline: the same curve for the nuisance features, to see whether the codec makes the leak stronger or weaker.

**Compute.**
ESTIMATE: ffmpeg re-encoding of 5,000 clips times 10 conditions in about 10 minutes on CPU; scoring minutes.

**Expected surprise or pitfall.**
HYPOTHESIS: ASVspoof-trained models fall toward chance at 8 kHz, and augmentation recovers part of it at a cost on clean audio.
Pitfall: if only one class is re-encoded, the codec becomes the label (the review's point about notebook 05's second H.264 pass).

---

# Part B. Video (6 ideas, beyond what the repo already does)

## D1. Laundering video: what one re-encode does to every detector we have (score 4)

**Hook.**
Every platform re-encodes uploads.
The repo already has six detectors and their cached scores; nobody has asked what survives a WhatsApp-grade re-encode.

**Core lesson.**
A detector that reads high-frequency traces dies with compression; one that reads motion or semantics may not.
The curve over CRF tells you which kind you have.

**Toy opener.**
One frame at CRF 18, 28, 38 and its high-pass residual; the generator's texture trace fades before the eye sees a difference.
Diagram: capture, generator, platform transcode, detector, with where each cue is lost.

**Real data.**
Already on disk: the 625-clip manifest and the DFDC sample (400 videos, Kaggle competition rules).
No new download.

**Methods and the honest baseline.**
Re-encode real and fake identically at CRF 23/30/38, at half resolution, and through two successive encodes.
Start from the raw source file, then normalise once (review item 10), so no class carries an extra pass.
Re-score: nuisance set, flow physics, surprise, DINOv2 probe, V-JEPA probe, and the DFDC winner's EfficientNet-B7.
Report AUC per generator per condition, and the nuisance row for each condition.

**Compute.**
ESTIMATE: about 30 minutes on MPS for the probes on a 160-clip subset; flow and surprise recomputation is the slow part (README timings: 0.32 s per frame pair, 1.6 s per window).

**Expected surprise or pitfall.**
HYPOTHESIS: the nuisance baseline and the DINOv2 probe fall fastest; surprise falls least.
Pitfall: lower quality also changes `sharpness`, which is in the nuisance set, so read each condition against its own nuisance row.

## D2. Does a deepfake have a pulse (score 4)

**Hook.**
Skin colour changes by a fraction of a grey level with every heartbeat, and a webcam can see it (remote photoplethysmography, rPPG).
Detectors such as FakeCatcher were built on the claim that fakes lose this signal.
Seibold et al. 2025 ("High-quality deepfakes have a heart!") show that current face swaps carry a valid heart rate, inherited from the driving video.

**Core lesson.**
A physically motivated cue can stop working when generators improve; test the assumption, not the detector.
It is the face-video counterpart of this repo's finding that fakes were less surprising, not more.

**Toy opener.**
A synthetic skin patch whose green channel oscillates at 1.2 Hz with amplitude 0.5 grey levels under noise; recover 72 bpm with a band-pass filter and an FFT.
Then the owner's own 30 s webcam clip against a finger on the wrist.
Diagram: face box to mean RGB trace to POS/CHROM projection to spectrum.

**Real data.**
Your own webcam clip (consented by definition, uncompressed if captured that way).
UBFC-rPPG: https://sites.google.com/view/ybenezeth/ubfcrppg, 42 shared videos, 640x480 at 30 fps, uncompressed, with pulse-oximeter ground truth, Google Drive and OneDrive links, "shared for research purpose", no formal licence (VERIFIED); size not stated and large because uncompressed (**UNVERIFIED**).
Fakes: the DFDC sample already on disk, with each fake's original as the paired real.

**Methods and the honest baseline.**
Classical POS or CHROM, no training.
Measure signal-to-noise of the pulse peak on: raw webcam, the same clip at CRF 23/30, DFDC originals, DFDC fakes.
Paired test: is the fake's estimated heart rate equal to its original's.
Baseline: the same pipeline on a background patch (must show no peak), and on a face-shaped photo.

**Compute.**
CPU only; ESTIMATE under 5 minutes for 100 clips.

**Expected surprise or pitfall.**
HYPOTHESIS: H.264 compression removes the pulse from DFDC reals and fakes alike, so the cue fails for a different reason than the one in the paper.
Pitfall: head motion and lighting flicker at 50 Hz alias into the heart-rate band.

## D3. Lip-sync mismatch from scratch (score 4)

**Hook.**
A dubbed or lip-synced fake can have a perfect face and a perfect voice, and still be wrong because the two do not belong together.
You can measure that with nothing but mouth opening and loudness.

**Core lesson.**
Cross-modal consistency is a cue that needs no fake in training; and the single-modality baselines decide whether a benchmark tests it at all.

**Toy opener.**
One talking-head clip: plot mouth opening (from landmarks) against the audio energy envelope, then shift the audio by 0, 3, 8 frames and watch the cross-correlation peak move.
Then swap in the audio of a different sentence by the same speaker.
Diagram: two streams, two encoders, one offset axis.

**Real data.**
GRID audio-visual corpus: https://zenodo.org/records/3625687, CC BY 4.0, open, 34 talkers, 1,000 sentences each, one video zip per talker of about 0.35 to 0.49 GB plus `audio_25k.zip` 2.6 GB (VERIFIED); four talkers are about 1.7 GB.
GRID speakers consented to a research corpus; shifting or swapping their audio makes a mismatch for measurement, not a fabricated statement.
Real manipulations: LAV-DF, https://huggingface.co/datasets/ControlNet/LAV-DF, one tar, 25.6 GB, gated with automatic approval after accepting terms, repo licence CC BY-NC 4.0 (VERIFIED); video counts **UNVERIFIED**.
Too large or gated for this laptop: AV-Deepfake1M, 404 GB, manual approval (VERIFIED); FakeAVCeleb, Google form, 500 real and 19,500 fake videos, rights not cleared per its own table (VERIFIED).
LipForensics code is MIT with weights on Google Drive but needs FaceForensics++ and 68-point landmarks (VERIFIED); a SyncNet checkpoint that loads on MPS is **UNVERIFIED**.

**Methods and the honest baseline.**
(a) Hand-built: correlation of mouth opening and audio envelope, peak offset and peak height.
(b) A small two-tower contrastive model trained on in-sync against shifted windows from 3 GRID talkers, tested on a 4th.
Baselines that must fail on a true sync task: audio-only and video-only classifiers, and silence duration at the start of the file.
I recall a 2025 paper reporting a leading-silence shortcut in FakeAVCeleb and AV-Deepfake1M (Smeu et al.); **UNVERIFIED** today, and worth testing on LAV-DF.

**Compute.**
ESTIMATE: landmarks for 400 three-second clips in about 10 minutes on CPU; the two-tower model about 30 minutes on MPS.

**Expected surprise or pitfall.**
HYPOTHESIS: the hand-built correlation already detects shifts above about 120 ms on GRID and is near chance on LAV-DF, where only a few words are replaced.
Pitfall: GRID sentences share one grammar, so a swapped sentence can still be half in sync.

## D4. Swap, reenactment, fully generated: the cross-manipulation matrix (score 3)

**Hook.**
"Deepfake" covers three different things: replace the identity (swap), keep the identity and drive the expression (reenactment), or generate the whole person.
A detector trained on one often does not see the others.

**Core lesson.**
The 5-by-5 train-on-row, test-on-column matrix is the honest summary of a face detector; the diagonal is the number papers quote.

**Toy opener.**
One original frame and its Deepfakes, Face2Face, FaceSwap and NeuralTextures versions with fake-minus-original maps; the changed region differs by method.
Diagram: which part of the pipeline each method replaces.

**Real data.**
FaceForensics++: https://github.com/ondyari/FaceForensics, 1,000 originals from 977 YouTube videos, four methods plus FaceShifter, access by Google form then a download script, FaceForensics Terms of Use (VERIFIED); sizes per compression level **UNVERIFIED**.
Celeb-DF v2 for the cross-dataset column: https://github.com/yuezunli/celeb-deepfakeforensics, 890 real and 5,639 fake videos, Google form, own terms of use (VERIFIED).
Kaggle mirrors exist (`xdxd003/ff-c23` 17.9 GB, licence "other"; `reubensuju/celeb-df-v2` 10.0 GB, licence "unknown") (VERIFIED by Kaggle CLI); their right to redistribute is **UNVERIFIED**, so request the forms.
Fully generated people: the Sora/Kling/ModelScope/CogVideo/SVD clips already used in `dfdc/` notebook 03.

**Methods and the honest baseline.**
Face crops with the original's boxes (DFDC lesson), 50 source videos per method, split by source video id.
Frozen DINOv2 or CLIP features plus logistic regression per training method; also the DFDC winner's B7 as a fixed column.
Nuisance row: compression level, crop sharpness, face box size.

**Compute.**
ESTIMATE: about 1 hour on MPS for 300 videos at 16 frames each.

**Expected surprise or pitfall.**
HYPOTHESIS: off-diagonal AUC is far below the diagonal, and NeuralTextures is the hardest column.
Pitfall: FF++ identities repeat across methods; a split by frame or by fake video leaks (the `ucf-crime-mobilenet` mistake in the ideas ledger).
Effort is in the access form and preprocessing, which is why the score is 3.

## D5. Reality check on Deepfake-Eval-2024 (score 3)

**Hook.**
This benchmark is media that real users flagged as suspicious in 2024: about 44 h of video, 56.5 h of audio and 1,975 images from 88 websites in 52 languages.
Its authors report that open-source detectors lose about 50% (video), 48% (audio) and 45% (image) of their AUC on it.

**Core lesson.**
One table per modality: our best detector's benchmark AUC next to its AUC on found media.

**Toy opener.**
Three items from the set with their provenance story, and the detector scores we would have given.

**Real data.**
https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024, CC BY-SA 4.0, gated with manual approval, evaluation only: training on it is prohibited (VERIFIED); total size **UNVERIFIED**.

**Methods and the honest baseline.**
Score, never train: the DFDC winner and the V-JEPA probe on a video subset, the V2 detectors on audio, the I2 probe on images.
Nuisance row per modality, and results split by source website as the cluster.

**Compute.**
ESTIMATE: about 1 hour on MPS for a 300-item subset per modality.

**Expected surprise or pitfall.**
HYPOTHESIS: file format and resolution predict the label better than any of our detectors.
Pitfall: labels come from human analysts; some "real" items are edited in ordinary ways.
The manual gate may take days, so start the request early.

## D6. DeepfakeBench as a harness (score 2)

**Hook.**
One codebase with 36 detectors (28 image, 8 video) and pretrained weights, built to compare them on equal terms.

**Core lesson.**
How a benchmark harness fixes preprocessing so that detectors, not pipelines, are compared.

**Real data and code.**
https://github.com/SCLBD/DeepfakeBench, CC BY-NC 4.0, weights in GitHub releases, preprocessed data on Google Drive and Baidu with rights "not cleared" for several sets (VERIFIED).
Its documentation mentions only GPU use, Python 3.7 and a Docker image with `--gpus all`; MPS support is not mentioned (VERIFIED).

**Compute.**
Needs a CUDA box in practice; on this laptop only reading the code and loading two or three checkpoints for inference is realistic (ESTIMATE).

**Expected pitfall.**
Environment work dominates; do D4 with frozen features first and come back only if a specific detector is wanted.

Not proposed again: text-to-video generalisation on GenVidBench (https://huggingface.co/datasets/jian-0/GenVidBench, 220.7 GB, not gated, no licence tag in the HF metadata although the repo README says CC-BY-NC-SA) is the main project's own subject.

---

# Part C. Still images (7 ideas)

## I1. Fake or JPEG: the format leak in GenImage (score 5)

**Hook.**
GenImage is the million-image benchmark for AI-image detection.
Grommelt et al. 2024 ("Fake or JPEG?") show that its real images are JPEGs of varying size while the generated ones are not, and that detectors learn this.
Removing the bias changed cross-generator performance by more than 11 percentage points for ResNet50 and Swin-T.

**Core lesson.**
The repo's nuisance rule, on the benchmark everybody cites.

**Toy opener.**
Save one photo as PNG and as JPEG quality 90; show the 8-by-8 block grid in the high-pass residual and the comb in the DCT coefficient histogram.
A 10-line "detector" that measures blockiness then scores the real benchmark.
Diagram: camera to JPEG to dataset, generator to PNG to dataset.

**Real data.**
Tiny GenImage: Kaggle `yangsangtai/tiny-genimage`, 8.35 GB, CC BY-NC-SA 4.0, 5,000 images per generator for 7 generators (VERIFIED by Kaggle CLI).
Unbiased Tiny GenImage: Kaggle `cartografia/unbiased-tiny-genimage`, 2.53 GB, CC BY-NC-SA 4.0, built to remove the bias (VERIFIED).
Full GenImage for reference: https://github.com/GenImage-Dataset/GenImage, 2,681,167 images, 8 generator folders, Google Drive and Baidu, CC BY-NC-SA 4.0 (VERIFIED); total size **UNVERIFIED** and too large for this laptop.
Real images are ImageNet, so ImageNet's own terms apply to them.

**Methods and the honest baseline.**
Nuisance classifier on file facts only: extension, width, height, file size per pixel, JPEG quantisation table, blockiness score.
A ResNet-18 or CLIP probe trained on the biased set, tested on (a) the biased test set, (b) the same images with every image re-saved as JPEG quality 96 at one size, (c) the unbiased set.
Leave-one-generator-out across the 7 generators; 7 clusters is still few, so report each.

**Compute.**
ESTIMATE: nuisance features in a few minutes on CPU; a frozen-feature probe on 14,000 images under 20 minutes on MPS.

**Expected surprise or pitfall.**
HYPOTHESIS: file facts alone give AUC above 0.95 on the biased set and about 0.5 on the unbiased one.
Pitfall: re-saving everything as JPEG removes the leak and also removes real generator traces; show both effects.

## I2. One CLIP probe, many generators (score 4)

**Hook.**
UnivFD (Ojha et al. 2023) trains one linear layer on frozen CLIP ViT-L/14 features of one GAN and detects diffusion images it never saw.
It is the image twin of this repo's DINOv2 and V-JEPA probes.

**Core lesson.**
A feature space that was not trained on the task generalises better than a network that was; and "better" still needs a per-generator table.

**Toy opener.**
A 2D projection of CLIP features for 200 real and 200 fake images from one generator, with the linear boundary, then drop in a second generator's points.
Diagram: frozen encoder, one trainable layer.

**Real data.**
Train: one generator from Tiny GenImage (see I1).
Unseen: the other six, plus Synthbuster, https://zenodo.org/records/10066460, one zip 12.37 GB, CC BY-NC-SA 4.0, open, 9 generators with 1,000 images each (DALL-E 2, DALL-E 3, Firefly, Midjourney v5, SD 1.3, 1.4, 2, XL, GLIDE), no JPEG compression or resampling applied (VERIFIED).
Synthbuster ships no real images; its prompts derive from RAISE-1k, which must be fetched separately (access and licence **UNVERIFIED**).
Code: https://github.com/WisconsinAIVision/UniversalFakeDetect, MIT, with `fc_weights.pth`; its own test data is about 19 GB (VERIFIED).

**Methods and the honest baseline.**
Logistic regression on CLIP ViT-L/14 image features; compare DINOv2 and a ResNet-50 trained end to end on the same images.
Also the nearest-neighbour variant from the paper.
Nuisance row from I1; all images passed through one identical resize and JPEG step before the encoder, and once without it.

**Compute.**
ESTIMATE: CLIP ViT-L/14 features for 15,000 images in 10 to 25 minutes on MPS.

**Expected surprise or pitfall.**
HYPOTHESIS: the probe transfers within the diffusion family and drops on DALL-E 3 and Firefly.
Pitfall: with no matched real set for Synthbuster, "real" comes from another source and source leaks; this must be said in the table.

## I3. Spectral fingerprints: what upsampling leaves in the Fourier plane (score 4)

**Hook.**
Average the noise residuals of a few hundred images from one generator, take the Fourier transform, and a pattern of bright dots appears that a camera never makes.
It is one of the most visual results in forensics.

**Core lesson.**
Where the artefact comes from (upsampling layers and the VAE decoder), and how fragile it is.

**Toy opener.**
Upsample white noise by 2 with nearest-neighbour, bilinear and transposed convolution; show the three spectra with their replicas and peaks.
Diagram: latent grid to decoder upsampling to pixel grid, with the spectral replica marked.

**Real data.**
Synthbuster (see I2): uncompressed, 9 generators, so the fingerprints are intact.
Real side: RAISE-1k (**UNVERIFIED** access) or any uncompressed photos of your own.

**Methods and the honest baseline.**
Denoise each image (a median or wavelet filter is enough), average the residual spectra per generator, plot the 9 fingerprints.
A detector from the azimuthally averaged spectrum (Durall et al. style) with logistic regression.
Then JPEG quality 75 and a 0.75 resize, and plot again.
Baseline: the same spectrum for two camera models, to show real sources have fingerprints too.

**Compute.**
CPU; ESTIMATE under 10 minutes for 2,000 crops of 512 px.

**Expected surprise or pitfall.**
HYPOTHESIS: the peaks are strong for the Stable Diffusion family and GLIDE, weak for DALL-E 3 and Firefly, and mostly gone after one JPEG and resize.
Pitfall: image content leaks into the average if fewer than about 100 images are used.

## I4. Reconstruction error and matched fakes (score 4)

**Hook.**
A latent diffusion model can reproduce its own images almost exactly through its autoencoder, and cannot do that for a photograph.
AEROBLADE (Ricker et al. 2024) turns that into a detector with no training.
Rajan et al. 2025 turn it around: pass real photos through the autoencoder to make fakes that match the real image in content and size, and train on those pairs.

**Core lesson.**
This is the image version of the repo's undone decisive experiment: matched fakes that differ from the real only in the generator's last step.

**Toy opener.**
One photo, encoded and decoded by the Stable Diffusion VAE; show original, reconstruction and the amplified difference.
Then the same for an SD-generated image: the difference is far smaller.
Diagram: image to encoder to latent to decoder, with the distance measured.

**Real data.**
Fakes: the SD 1.4, SD 2 and SDXL folders of Synthbuster (see I2), with DALL-E 3 and Firefly as generators whose autoencoder we do not have.
Reals: Tiny GenImage's ImageNet images (I1) or own photos.
Code: https://github.com/jonasricker/aeroblade (method VERIFIED; licence not stated on the page, **UNVERIFIED**).
DIRE for comparison only: https://github.com/ZhendongWang6/DIRE, archived read-only since 2025-07-08, needs full diffusion inversion and data from Baidu (VERIFIED); it is not laptop work.

**Methods and the honest baseline.**
AEROBLADE score: LPIPS distance between image and reconstruction, minimum over two or three autoencoders.
Aligned training: 1,000 real images and their VAE round trips, a small classifier, tested on truly generated images.
Baselines: plain JPEG round-trip error (does any codec do the same), image sharpness, and resolution.

**Compute.**
ESTIMATE: one VAE round trip at 512 px takes well under a second on MPS; 3,000 images times 2 autoencoders in 30 to 60 minutes.

**Expected surprise or pitfall.**
HYPOTHESIS: reconstruction error also tracks image complexity, so flat real images look "generated"; a per-image complexity control is needed.
Pitfall: resizing an image before the VAE changes the answer; keep native resolution or crop, never rescale.

## I5. Which model made it: attribution and the unknown class (score 4)

**Hook.**
A fraud investigator asks not only "is it fake" but "which tool made it".
Synthbuster gives the same prompts to 9 generators, so content is held constant and only the generator differs.

**Core lesson.**
Closed-set attribution is easy and misleading; the real question is what the classifier says about a generator it has never seen.

**Toy opener.**
The same prompt from 9 generators in a grid, then the 9-by-9 confusion matrix of a tiny classifier.
Diagram: closed set against open set, with a reject region.

**Real data.**
Synthbuster (see I2), with `prompts.csv` to split by prompt (VERIFIED that prompts are listed).

**Methods and the honest baseline.**
9-way logistic regression on (a) spectral residual features from I3 and (b) CLIP features from I2, split by prompt.
Open-set arm: hold one generator out, train on 8, and measure how often the held-out one is rejected at a fixed false-reject rate.
Nuisance row: image width, height, aspect ratio and file size, which differ by generator.

**Compute.**
Reuses I2 and I3 features; ESTIMATE under 10 minutes extra.

**Expected surprise or pitfall.**
HYPOTHESIS: image dimensions alone attribute most generators; SD 1.3 and SD 1.4 are confused with each other; after a common crop and JPEG the spectral features fall and CLIP features hold.
Pitfall: attribution accuracy on a held-out generator is undefined; only the reject rate means anything.

## I6. Where was it edited: inpainting localisation (score 3)

**Hook.**
Most harmful image fakes are a real photo with one region replaced.
The question changes from "real or fake" to "which pixels".

**Core lesson.**
A localisation claim needs a ground-truth mask, the test the DFDC tutorial already applies to Grad-CAM.

**Toy opener.**
Paste a VAE-round-tripped patch into a real photo and find it with a block-wise noise-residual map.
Diagram: splice (only the masked region changes) against full regeneration (every pixel passes through the decoder).

**Real data.**
TGIF: https://github.com/IDLabMedia/tgif-dataset, CC BY-SA 4.0, 3,124 authentic MS-COCO images, 74,976 manipulated images from SD2, SDXL and Photoshop/Firefly, masks included; TGIF2 adds 196,812 FLUX.1 images (VERIFIED).
Download is from a university cloud folder; sizes and whether subsets can be pulled are **UNVERIFIED**.

**Methods and the honest baseline.**
Patch-level versions of I3 (spectral residual) and I4 (reconstruction error), scored by IoU and pixel AUC against the masks.
Grad-CAM of the I2 probe against the same masks, with the randomised-weights check from notebook 04.
Baselines: a centre-blob prior and a saliency map, because inpainted objects sit where objects sit.

**Compute.**
ESTIMATE: 500 images at 1024 px in about 1 hour on MPS.

**Expected surprise or pitfall.**
HYPOTHESIS: spliced edits localise and fully regenerated edits do not, because every pixel then carries the decoder's trace.
Pitfall: JPEG re-saving after the edit resets the block grid over the whole image.

## I7. CIFAKE in ten minutes, then find its leak (score 3)

**Hook.**
The standard beginner dataset: 60,000 CIFAR-10 images and 60,000 Stable Diffusion images at 32 by 32.
Public notebooks reach high accuracy quickly; few ask why.

**Core lesson.**
A fast warm-up for the image track, and practice at leak hunting on a dataset that fits in memory.

**Real data.**
Kaggle `birdy654/cifake-real-and-ai-generated-synthetic-images`, 109.6 MB, 60,000 real and 60,000 synthetic (VERIFIED by Kaggle CLI); licence tag is "other", actual terms **UNVERIFIED**.

**Methods and the honest baseline.**
A small CNN, then the nuisance classifier: mean colour, contrast, high-frequency fraction, JPEG blockiness, file size.
Test the CNN on Tiny GenImage downsampled to 32 px as the unseen generator.

**Compute.**
ESTIMATE: 10 minutes on CPU or MPS.

**Expected surprise or pitfall.**
HYPOTHESIS: the fakes were downsampled from 512 px and the reals were not, so the detector learns resampling smoothness; it then fails on any other 32 px source.
This is a standard Kaggle notebook topic; only the leak hunt is new.

---

# Part D. Watermarks and provenance (3 ideas)

## W1. AudioSeal attack lab (score 5)

**Hook.**
Detection asks "does this look fake"; watermarking asks "did a cooperating generator sign this".
AudioSeal embeds an inaudible mark and its detector outputs a probability for every 1/16,000 s, so you can see exactly which part of a clip is marked.
You can then try to wash it out, and hear what each attack costs.

**Core lesson.**
A watermark is a different guarantee with a different failure: it says nothing about generators that do not cooperate, and robustness is a curve.

**Toy opener.**
Hide a 16-bit message by adding a tiny pseudo-random sequence to a sine wave and recover it by correlation; then low-pass the signal and lose it.
Diagram: generator plus embedder, channel with attacks, detector.

**Real data and code.**
AudioSeal: https://github.com/facebookresearch/audioseal, `pip install audioseal`, MIT for code and weights, 16-bit message, per-sample detection (VERIFIED); model size and CPU speed not stated (**UNVERIFIED**).
Audio: LJSpeech (public domain, see V3) and the synthetic clips from V3.

**Methods and the honest baseline.**
Mark 200 clips, leave 200 unmarked, and measure detection AUC and bit accuracy after: MP3 and Opus at several bitrates, resampling, added noise, time stretch, cropping to 1 s, splicing marked into unmarked speech, a neural-codec round trip, and re-synthesis by a vocoder.
Plot detection against a quality measure for each attack.
Baseline: the detector's false positive rate on 2,000 unmarked clips, with a Clopper-Pearson interval, because the claim "1 in a million" cannot be shown with 200.

**Compute.**
ESTIMATE: CPU, under 20 minutes.

**Expected surprise or pitfall.**
HYPOTHESIS: classical codecs barely hurt and a neural codec or vocoder round trip removes the mark at little audible cost.
Pitfall: an attack that destroys the speech also "removes" the mark; always report quality beside detection.

## W2. C2PA content credentials by hand (score 4)

**Hook.**
The industry's main provenance answer is not a detector at all: a signed manifest inside the file that says which device or tool made it and what was edited.
Twenty lines of Python show what it proves and what a screenshot does to it.

**Core lesson.**
Provenance proves where a signed file came from; a missing credential proves nothing.

**Toy opener.**
Hash a file, sign the hash with a private key, verify with the public key; change one byte and verify again.
Diagram: asset, claim, signature, certificate chain; then the same picture after a re-save.

**Real data and code.**
`c2pa-python`: https://github.com/contentauth/c2pa-python, Apache-2.0 and MIT, `pip install c2pa-python`, reads, validates and signs manifests, Python 3.10 or later (VERIFIED); a prebuilt macOS arm64 wheel is **UNVERIFIED**.
Test files: https://github.com/c2pa-org/public-testfiles, CC BY-SA 4.0, positive and negative cases for spec 2.2 and legacy 1.4 (VERIFIED).

**Methods and the honest baseline.**
Read 20 good and 20 bad test files and tabulate the validation status of each.
Sign one of your own photos with a self-made test certificate, edit it with a manifest and without one, re-save as JPEG, screenshot it.
Count which operations keep, break or silently drop the credential.

**Compute.**
CPU, seconds.

**Expected surprise or pitfall.**
The stripped file validates as "no credential", not as "tampered"; that asymmetry is the lesson.
Pitfall: a self-signed certificate is not on any trust list, so say what "valid" means in each cell.

## W3. Image watermark lab (score 3)

**Hook.**
Four generations of image watermark in one notebook: a frequency-domain mark (the one Stable Diffusion's reference code applied), a learned mark with a pixel mask, a mark trained into the decoder, and a mark hidden in the starting noise.

**Core lesson.**
Each design trades capacity, invisibility and robustness differently, and a regeneration attack (encode and decode with a VAE) is the test that separates them.

**Toy opener.**
A least-significant-bit mark that one JPEG save destroys.
Diagram: where each method puts the mark (pixels, DCT coefficients, decoder weights, initial noise).

**Real data and code.**
`invisible-watermark`: MIT, `dwtDct`, `dwtDctSvd`, `rivaGan`; its own README says not robust to resize or aspect-changing crop (VERIFIED).
Watermark Anything: https://github.com/facebookresearch/watermark-anything, MIT for code and the SA-1B model, 32-bit localised marks, falls back to CPU (VERIFIED).
Stable Signature: https://github.com/facebookresearch/stable_signature, CC BY-NC, 48-bit extractor and an SD2 decoder (VERIFIED).
Tree-Ring: https://github.com/YuxinWenRick/tree-ring-watermark, MIT, needs DDIM inversion and pins diffusers 0.11.1 (VERIFIED).
SynthID: only the text watermark is open (Apache-2.0, https://github.com/google-deepmind/synthid-text) (VERIFIED); public image or audio SynthID detectors are **UNVERIFIED**.
Images: own photos or Tiny GenImage.

**Methods and the honest baseline.**
Bit accuracy and detection rate after JPEG, resize, crop, rotation, blur, and a VAE round trip; false positives on 1,000 unmarked images.

**Compute.**
ESTIMATE: the first two run on CPU in minutes; Stable Signature and Tree-Ring need Stable Diffusion 2 at 512 px, feasible on MPS for about 50 images in under an hour, better on a GPU.

**Expected surprise or pitfall.**
HYPOTHESIS: the DWT-DCT mark fails at a 50% resize (its README says so) and all pixel-space marks fall to the VAE round trip; Tree-Ring survives more but costs a full inversion per check.
Pitfall: old pinned dependencies in the Tree-Ring repo; budget time for that or describe it only.

---

# Part E. The industry, people and attacks (3 ideas)

## E1. The detector at the bank: base rates, costs and the threat model (score 4)

**Hook.**
In early 2024 an employee of the engineering firm Arup made 15 transfers totalling HK$200 million (about US$25.6 million) after a video call in which the CFO and colleagues were deepfakes.
The FTC reports US$12.5 billion of consumer fraud losses for 2024, of which US$2.95 billion were imposter scams (all kinds, not only AI).
Deloitte projects generative-AI-enabled fraud in the US rising from US$12.3 billion in 2023 to US$40 billion by 2027; that is a forecast built on FBI IC3 categories, not a measurement.

**Core lesson.**
A detector's AUC is not its usefulness.
At one fake in 10,000 calls, a detector with 99% recall and a 1% false positive rate is wrong in about 99 of 100 alarms (my arithmetic: 0.99 true alarms against 100 false ones per 10,000).

**Toy opener.**
A slider notebook: prevalence, true positive rate, false positive rate, cost of a missed fraud, cost of a blocked customer; output is precision and expected cost per 10,000 calls.
Diagram: the attack surface of a remote identity check, with presentation attacks (a screen held to the camera) against injection attacks (a virtual camera feeding the fake stream directly).

**Real data.**
No download: the ROC curves of the repo's own detectors (notebooks 03, 04, `dfdc/` 02), re-read at fixed false positive rates of 1%, 0.1% and 0.01%.
Figures above: Arup (VERIFIED from press reports), FTC (VERIFIED from FTC release coverage), Deloitte (VERIFIED), Deepfake-Eval-2024 AUC drops (VERIFIED from the paper abstract).

**Methods and the honest baseline.**
True positive rate at fixed false positive rate with a Clopper-Pearson interval; with 433 real clips the smallest measurable false positive rate is about 0.7% (3 divided by 433, rule of three), so 0.01% cannot be claimed.
Baseline: the procedural control (call back on a known number), costed in the same table.

**Compute.**
CPU, seconds.

**Expected surprise or pitfall.**
None of the repo's detectors can support an operating point a bank would use, for lack of real negatives, not for lack of AUC.
Pitfall: loss figures mix reported and estimated totals; label each as measured or forecast.

## E2. You against the machine: a blind test on yourself (score 4)

**Hook.**
A 2024 meta-analysis of 56 papers and 86,155 participants (Diel et al.) puts human deepfake detection at 55.54% [48.87, 62.10], not reliably above chance; by modality audio 62.08%, video 57.31%, images 53.16%.
Mai et al. 2023 found 73% for speech fakes with 529 listeners.
The fastest way to believe it is to take the test.

**Core lesson.**
Humans and detectors fail on different items; and a test with 60 items has a wide interval, for people as for models.

**Toy opener.**
Six items with the answer shown, to calibrate; then the blind run.

**Real data.**
60 items drawn at random and balanced from sets already used: 20 voice clips (V2 or V3), 20 images (Synthbuster or Tiny GenImage), 20 video clips (the repo's manifest).
Answers and confidence recorded by an `ipywidgets` form to a CSV in a gitignored folder.

**Methods and the honest baseline.**
Accuracy and AUC from your confidence ratings, with a binomial interval (about plus or minus 12 points at 60 items, my arithmetic).
The same 60 items scored by each modality's detector; a 2-by-2 table of who was right; then a second run where you see the detector's score first.
Baseline: your accuracy when you can see only the file's resolution and length.

**Compute.**
None beyond cached scores; about 30 minutes of the owner's time.

**Expected surprise or pitfall.**
HYPOTHESIS: you beat chance clearly on the 2023 video generators and not on voice or on current image generators.
Pitfall: one participant who built the datasets is not a naive subject; ask two other people to take it and report each separately.

## E3. Attack the detector: adversarial noise and transfer (score 3)

**Hook.**
A fraudster who knows a detector exists will optimise against it.
A perturbation too small to see or hear can flip a detector's answer.

**Core lesson.**
White-box robustness is close to zero for any differentiable detector; the practical question is whether an attack transfers to a detector the attacker has not seen, and whether it survives re-encoding.

**Toy opener.**
A 2D logistic regression with the gradient arrow drawn; one step across the boundary.

**Real data.**
Reuses I2 (CLIP probe and a ResNet on images) and V2 (SSL probe on audio).

**Methods and the honest baseline.**
FGSM and 10-step PGD on fake samples only, at three budgets.
Transfer matrix: attack built on detector A, scored on detector B.
Then JPEG or Opus after the attack, to see whether laundering removes the adversarial noise or the detector's cue first.
Baseline: random noise of the same norm.

**Compute.**
ESTIMATE: minutes on MPS for 200 samples.

**Expected surprise or pitfall.**
HYPOTHESIS: attacks succeed at budgets below visibility, transfer poorly from CLIP to the spectral detector, and partly die under JPEG.
Pitfall: gradients through CLIP's preprocessing resize must be included, or the attack is not what a real attacker would run.
This uses standard attack methods on our own detectors and synthetic or dataset samples; no media of real people is produced.

---

# Recommended order for the next three tutorials

1. **V1, the silence shortcut.**
It opens the voice track with the repo's own central idea (measure the cheapest leak first), needs one 7.1 GB download and CPU only, and its headline numbers are published, so our result can be checked against 85% accuracy and 15.1% EER.
Its silence and duration features are then reused as the nuisance row of V2, V3, V5 and D3.
2. **I1, fake or JPEG, with I2 as its second half.**
It opens the image track on small Kaggle-hosted data (8.35 GB and 2.53 GB), and the frozen CLIP features computed for it serve I2, I5, I6 and E3.
What must be true for it to be worth doing: the file-facts classifier separates the biased set and not the unbiased one.
3. **W1, the AudioSeal attack lab.**
It is the first tutorial that is not a classifier, it is audible, it runs on CPU, and it gives the provenance half of the industry picture that E1 and W2 then build on.

If the third should be a video tutorial instead, take **D1** (laundering, all data already on disk) or **D2** (pulse, the owner's webcam plus the DFDC sample).
Both avoid new gated downloads; D2 is the more surprising of the two.
The gated requests (FaceForensics++, Celeb-DF, Deepfake-Eval-2024, LAV-DF, MLAAD) cost nothing to send now and unblock D3, D4 and D5 later.

# What I did not check

- No code was run for any idea; every compute figure is an ESTIMATE and every expected result is a HYPOTHESIS.
- Free disk space on the laptop; the top three need about 7 GB, 11 GB and 3 GB.
- The In-the-Wild licence conflict (CC BY-SA on HF against CC BY-NC on the project page).
- Licences or sizes marked **UNVERIFIED** above: LibriSpeech, JSUT, Piper, RAISE-1k, UBFC-rPPG size, FaceForensics++ sizes, TGIF sizes, MLAAD size, Deepfake-Eval-2024 size, CIFAKE terms, AEROBLADE licence, full GenImage size, GRID video file format.
- Whether pretrained AASIST and SyncNet checkpoints load on MPS.
- The Smeu et al. silence-shortcut claim for audio-visual sets, cited from memory.
- Whether each "not a standard Kaggle notebook" idea is truly absent from Kaggle; I searched Kaggle datasets, not notebooks.

# Sources (all opened 2026-11-21)

- ASVspoof 2019: https://datashare.ed.ac.uk/handle/10283/3336 ; database paper https://arxiv.org/abs/1911.01601
- ASVspoof 5: https://zenodo.org/records/14498691
- Silence shortcut, Müller et al. 2021: https://arxiv.org/abs/2106.12914
- In-the-Wild: https://huggingface.co/datasets/mueller91/In-The-Wild ; https://deepfake-total.com/in_the_wild
- MLAAD: https://huggingface.co/datasets/mueller91/MLAAD ; https://deepfake-total.com/mlaad
- WaveFake: https://zenodo.org/records/5642694
- LJSpeech: https://keithito.com/LJ-Speech-Dataset/
- Kokoro-82M: https://huggingface.co/hexgrad/Kokoro-82M
- GRID corpus: https://zenodo.org/records/3625687
- LAV-DF: https://github.com/ControlNet/LAV-DF ; https://huggingface.co/datasets/ControlNet/LAV-DF
- AV-Deepfake1M: https://huggingface.co/datasets/ControlNet/AV-Deepfake1M
- FakeAVCeleb: https://github.com/DASH-Lab/FakeAVCeleb
- LipForensics: https://github.com/ahaliassos/LipForensics
- FaceForensics++: https://github.com/ondyari/FaceForensics
- Celeb-DF: https://github.com/yuezunli/celeb-deepfakeforensics
- DeepfakeBench: https://github.com/SCLBD/DeepfakeBench
- rPPG in deepfakes, Seibold et al. 2025: https://www.frontiersin.org/articles/10.3389/fimag.2025.1504551/full
- UBFC-rPPG: https://sites.google.com/view/ybenezeth/ubfcrppg
- Deepfake-Eval-2024: https://arxiv.org/abs/2503.02857 ; https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024
- GenVidBench: https://huggingface.co/datasets/jian-0/GenVidBench
- GenImage: https://github.com/GenImage-Dataset/GenImage ; https://arxiv.org/abs/2306.08571
- Fake or JPEG, Grommelt et al. 2024: https://arxiv.org/abs/2403.17608
- Tiny GenImage, Unbiased Tiny GenImage, CIFAKE, ASVspoof and FF++/Celeb-DF mirrors: `kaggle datasets list` and `kaggle datasets metadata` on this Mac
- Synthbuster: https://zenodo.org/records/10066460
- UnivFD: https://github.com/WisconsinAIVision/UniversalFakeDetect
- AEROBLADE: https://github.com/jonasricker/aeroblade
- Aligned datasets, Rajan et al.: https://arxiv.org/abs/2410.11835
- DIRE: https://github.com/ZhendongWang6/DIRE
- TGIF: https://github.com/IDLabMedia/tgif-dataset
- Community Forensics (small, 265 GB, CC BY-NC-SA, not used above): https://huggingface.co/datasets/OwensLab/CommunityForensics-Small
- AudioSeal: https://github.com/facebookresearch/audioseal
- Stable Signature: https://github.com/facebookresearch/stable_signature
- Tree-Ring: https://github.com/YuxinWenRick/tree-ring-watermark
- Watermark Anything: https://github.com/facebookresearch/watermark-anything
- invisible-watermark: https://github.com/ShieldMnt/invisible-watermark
- SynthID Text: https://github.com/google-deepmind/synthid-text
- C2PA: https://github.com/contentauth/c2pa-python ; https://github.com/c2pa-org/public-testfiles
- Arup case: https://fortune.com/europe/2024/05/17/arup-deepfake-fraud-scam-victim-hong-kong-25-million-cfo/
- FTC 2024 fraud data: https://www.ftc.gov/news-events/news/press-releases/2025/03/new-ftc-data-show-big-jump-reported-losses-fraud-125-billion-2024
- Deloitte forecast: https://www.deloitte.com/us/en/insights/industry/financial-services/deepfake-banking-fraud-risk-on-the-rise.html
- Human performance meta-analysis, Diel et al. 2024: https://doaj.org/article/a2803c8a1b9441458f000fd0fe82ea47
- Mai et al. 2023, PLOS ONE: https://doi.org/10.1371/journal.pone.0285333
