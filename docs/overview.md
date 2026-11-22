# Deepfake detection: what we measured

Written for someone who knows machine learning but not the deepfake literature.
Every number below comes from a notebook in this repository; the folder READMEs have the details, the confidence intervals and the caveats.
AUC is the usual one: 0.5 is a coin toss, 1.0 is perfect.

## The one idea behind everything

A detector learns whatever separates its training "real" from its training "fake".
In almost every public dataset we opened, something other than the fakery separates them: the file format, the image size, the frame rate, the silence before the first word.
So the first job is always the same: **find the cheap shortcut, remove it, and see what is left.**

---

## 1 · The famous face-swap detector catches face swaps, and only face swaps

The winner of Kaggle's US$1 M Deepfake Detection Challenge (2020) is an EfficientNet-B7 on face crops.
We ran it, unchanged, on fakes it never saw.

![one person, five fakes](overview/one_person_five_fakes.png)

*One real person (left) and five fakes made from the same video. Bottom row: where the pixels changed. The three **swaps** (Deepfakes, FaceSwap, FaceShifter) put another person's face in; the two **re-enactments** (Face2Face, NeuralTextures) keep the person's own face and only move it.*

![winner per method](overview/auc_per_method.png)

| fakes | AUC |
|---|---|
| face swaps (FaceForensics++, Celeb-DF) | 0.94 - 0.97 |
| expression re-enactment (FaceForensics++) | 0.54 - 0.57, a coin toss |
| fully generated people (Sora, Kling) | 0.47 - 0.58, a coin toss |
| real web videos called "fake" | 41% of them |

**In plain words:** the detector learned "a foreign face was pasted in". If nothing was pasted, it has nothing to find. And it flags 41% of ordinary web videos as fake.
Notebooks: `dfdc/` 03 and 04.

## 2 · A popular AI-image benchmark is solved by the file header

![image leak](overview/image_leak.png)

In GenImage (a widely cited benchmark), every real photo is a JPEG and every AI image is a PNG. One bit, "is it a PNG?", scores AUC **1.000**.
A "fixed" version converts everything to JPEG, but the AI images are still square at 256 or 512 px, so the image size alone still scores 0.737.
A real model (a linear probe on frozen CLIP features) barely cares: 0.926 after we equalise format and size, 0.929 on the fixed benchmark. The hardest generator was the most recent and most photographic one (Midjourney, 0.876).
On nine newer generators (Synthbuster: DALL·E 3, Midjourney v5, Firefly, SD-XL ...) the same probe seems to catch 64-95% at 5% false alarms, but at that threshold it also flags 63.5% of real video frames: HYPOTHESIS: it learned "not an ImageNet photo" (the control frames also differ in codec, scaling and blur, so the cause is not isolated). Wang et al.'s ResNet-50 is calibrated on the same frames (2.3%) and catches almost none of the new generators, measured after a 4.6x downscale and JPEG that may remove the trace it reads. A real/fake score needs real and fake from the same source.
Notebooks: `images/` 01 and 03.

## 3 · Fake voices are given away by silence

![silence](overview/silence.png)

In ASVspoof 2019 (the standard benchmark for fake speech), the fake recordings start talking sooner than the real ones.
The length of the silence before the first word, one number and no model, detects fakes from 13 unseen systems with AUC 0.88. That is about as good as the official baseline detector (equal error rate 16.1% vs 17.1%).
Cut the silence off every file, and the baseline detector's error rises from 17% to 27%.
In the replay version of the benchmark (a recording played back through a loudspeaker) the shortcut disappears, and a detector trained on synthetic voices is at chance (AUC 0.46) on replayed ones.
In the wild the shortcut reverses: on In-the-Wild (online fakes of 54 public figures) the fakes have *more* leading silence (median 0.23 s vs 0.00 s). The benchmark-trained detectors fall to chance or worse (LFCC equal error rate 17.1% -> 57.5%); the same features trained on In-the-Wild, other speakers held out, reach 7.2%.
On WaveFake (the same sentences re-voiced by seven vocoders) leading silence carries no information (trailing silence a little: AUC 0.61-0.64), and a detector trained on six vocoders finds the seventh (error 0.5-6.5%), with one reader and one microphone.
Notebooks: `voice/` 01, 02, 05, 06.

## 4 · Watermarks survive MP3 but not a neural codec

![attack map](overview/attack_map.png)

Instead of detecting fakes, a generator can sign its output. Meta's AudioSeal hides a 16-bit message in speech and finds it again sample by sample.
MP3, AAC, Opus, a phone line and filters do nothing to it (100% found, message intact), and it never fired on 2,500 clean clips.
But one pass through a neural audio codec (EnCodec), which damages the sound less than a phone call, **erases the message every time** and makes clean speech look faintly marked.
So "no watermark found" proves nothing.
Notebook: `voice/` 03.

## 5 · A good AUC is not a useful detector

![base rate](overview/base_rate.png)

If 1 call in 10,000 is a fake, a detector that catches 99% of fakes with 1% false alarms is wrong in 99 of 100 alarms.
Our own voice detector (AUC 0.91) catches 49% of fakes at 1% false alarms and 29% at 0.01%.
To even *claim* a 0.01% false-alarm rate you need about 30,000 clean real examples with no alarm; none of the public datasets we used has that many.
In a simple cost model, the cheapest policy is "call the customer back on a known number when the detector alarms": the detector only decides who gets the call.
Notebook: `industry/` 01.

## 6 · Physics is not the giveaway we hoped for

The original question of this repository: do AI videos break physics (things fall wrong, liquids misbehave), and can we measure that?
Hand-built physics features from optical flow did not generalise to new sources and generators (AUC 0.50 on average).
What did work is a learned video representation: a linear probe on frozen V-JEPA 2 features caught clips from generators it never saw (Kling 0.90-0.97, Sora 0.88).
Surprise: generated clips were *less* surprising to the world model than real ones, not more.
Notebooks: `notebooks/` 00-05; README "Findings".

## 7 · A forwarded video keeps its ranking but loses its threshold

![laundering](overview/laundering.png)

We sent FaceForensics++ fakes and their originals through nine everyday re-encodings (messenger-style, two re-uploads, 240p, a screen recording, heavy compression, a blur) and scored them with the DFDC winner again.
The AUC hardly moves for ordinary re-uploads (Deepfakes 0.95 clean, 0.90-0.94 after).
The fixed threshold of 0.5 is what breaks: a messenger forward drops the share of fakes caught from 90% to 75-78%, heavy compression (CRF 40) to 50-65%, and a blur makes 32.5% of the *real* videos look fake.
**In plain words:** a detector tuned on clean files needs its threshold re-set for every channel the video came through.
Notebook: `dfdc/` 06.

## 8 · A phone line breaks a fake-voice detector

![audio laundering](overview/audio_laundering.png)

The same idea for speech: twelve channels (MP3, Opus, a phone line, background noise, a neural codec, silence padding) in front of three ASVspoof detectors.
MP3 at 64 kb/s saturates the LFCC detector: every file, real or fake, scores 1.0 (EER 0.500). A phone line gives EER 0.546, worse than a coin.
Opus voice notes and the EnCodec codec keep the ranking (EER 0.16-0.19) but flag 97-100% of real callers at the clean threshold.
Padding the fakes with half a second of silence blinds the silence detector of section 3 completely (100% missed).
Notebook: `voice/` 04.

## 9 · Re-dubbed videos: the lips are *too* well synced

LAV-DF replaces a few words in a real video: in the audio, in the mouth, or both.
Clip length alone separates real from fake with AUC 0.63 (the edited clips are longer), and bitrate adds a little more.
We measured lip sync from scratch (mouth opening against loudness): real speech correlates r = 0.17 at a 40 ms lag, shuffled pairs 0.02.
Inside re-rendered segments the sync is *higher* than in real speech (0.60 vs 0.14), so a rule "badly synced = fake" misses exactly the best fakes; where only the video was changed, the sync drops (-0.13).
Notebook: `av/` 01.

## 10 · Signing works, until someone re-saves the file

Content credentials (C2PA) sign a picture when it is made.
We built the signing chain by hand and put one picture through nine everyday operations.
A single flipped bit, an added comment or a credential copied onto another picture all give "Invalid": the signature is exact.
But a re-save, a crop in an ordinary editor, a screenshot or ten lines of Python that strip the metadata all give "no credential", which looks the same as any unsigned photo, including one labelled "AI-generated" before stripping.
**A credential found is strong evidence; a missing one proves nothing** (the same lesson as the audio watermark in section 4).
Notebook: `provenance/` 01.

## 11 · Which generator made it? Often yes, but not for a new one

A linear probe on CLIP features names the generator of an AI image (7 generators plus "real") in 76.3% of cases, balanced; the two Stable Diffusion variants are confused with each other 19% of the time.
Leave one generator out of training and its images are flagged as "unknown" in only 7-19% of cases; Midjourney images are called *real* 43% of the time.
Notebook: `images/` 02.

## 12 · One grey level fools a detector

![mouse to Obama](overview/mouse_to_obama.png)

A detector is a function with a gradient, and its weights are often public.
Moving every pixel by at most one grey level of 255 (invisible, PSNR 51 dB) in the direction the gradient gives made the DFDC winner call 100% of the fake face crops it had caught "real", and 95% of the real ones "fake". Random noise of the same size changed nothing.
We reproduced Carlini & Farid (2020) on the detector they attacked: flipping the lowest bit of 1.25% of the pixel values (the median) hides a fake; every value allowed, the AUC falls from 0.96 to 0.03.
Two limits: a re-save undoes much of a one-grey-level attack, and the attack needs the model. The first limit is weak: an attack trained through random JPEG re-saves, with a budget of 8 grey levels, still fooled the winner on 100% of frames after a YouTube-quality H.264 encode it never saw (6 videos). A surrogate we trained ourselves transferred nothing; the detector's own second public checkpoint transferred almost everything (AUC 0.34 at one grey level).
The picture above is the same mechanism aimed at a label: a cartoon mouse drawn from circles that CLIP calls "Barack Obama" with 95.5% after a one-grey-level change. A second CLIP model still says "Mickey Mouse", and one JPEG save undoes it. No photo of anyone is used: "Barack Obama" is only a sentence CLIP compares the picture with.
Why it works (Goodfellow 2015, reproduced): a network is close to linear in its pixels, and a tiny change on every one of many pixels adds up. On a linear CIFAR-10 model, the change needed to flip the median image fell from 20.6 to 3.0 grey levels when the same picture was upscaled from 192 to 49,152 inputs.
A video world model is no safer: a 2-grey-level change computed through V-JEPA 2 hid all 8 matched fakes from its probe. A detector with no gradient is no safer either: through a differentiable stand-in, a 4-grey-level change hid 7 of the 9 fakes the flow-physics detector had caught.
What does help is a second detector that works differently: each of those two attacks left the other detector flagging the clips (after the 2026-11-22 fix, BPDA hides all 12 fakes from flow physics while V-JEPA still flags all 12). An attacker who attacks both at once is not yet tested.
An ensemble of the same recipe is no defence: a change made on one of the DFDC winner's checkpoints fooled the average of two on 90% of fakes at one grey level.
A change on few pixels instead of all of them is weak at full resolution: changing 1 pixel fooled a small CIFAR network on 25.5% of 32 × 32 images and the DFDC winner on 0 of 12 face crops.
Notebooks: `attacks/` 01-10.

---

## If someone sends you a suspicious video or call

1. **Ask how it reached you**, not just what it shows. Every platform re-compresses, and compression removes the fine traces detectors use.
2. **A detector score is a hint, not a verdict.** Know which kind of fake it was trained on; a face-swap detector says nothing about a fully generated video.
3. **Check out of band.** Call the person back on a number you already have. It works however good the fake is.
4. **A watermark or credential found is strong evidence; none found proves nothing.**
5. **A model's label is evidence about the model, not about the picture.** If its weights are public, anyone can choose the label it gives.

## What is still open

* Matched fakes (`notebooks/` 06): 12 scenes, real vs Stable Video Diffusion from the same first frame. The same first frame was not enough: the file format alone still told them apart, 12 of 12. After re-encoding the real clips to the generator's format, V-JEPA and the hand-built motion features both pick the fake in 11 of 12 pairs. Small, one generator the probes had seen; an unseen generator on the same frames is next.
* "Does a deepfake have a pulse?" (`dfdc/` 05): on 600 FaceForensics++ videos the real faces show no more heartbeat signal than the wall behind them, so "no pulse" cannot separate real from fake there. A pulse we write in ourselves is found and survives normal compression; the natural one was too weak before that.
* The full queue is in `docs/HANDOFF.md`.
