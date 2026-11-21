# DFDC tutorial: what the Deepfake Detection Challenge winners did, and what it teaches

A teaching companion to the main project.
The main project asks whether physics can expose AI-generated video *without* faces.
This folder looks at the most famous *face* deepfake competition: Kaggle's Deepfake Detection Challenge (DFDC, 2020, USD 1 M prize pool, 2,114 teams).
It explains what the top five did, rebuilds the winner's recipe at laptop scale on 400 labelled videos, runs the real winning model, and tests whether a face-swap detector catches fully generated people.

## The story in five lines

1. Every DFDC fake is a real video with one actor's face replaced by another's; everything else is the original's.
2. The winners all cropped faces, fine-tuned big ImageNet CNNs (mostly EfficientNet-B7), hid parts of the face during training, and averaged frame scores with care.
3. On a public test set made the same way as the training data, the best models looked excellent.
4. On the hidden test set, half real internet video, the winner reached 65% accuracy; on the internet half alone its log loss was 0.66, close to a coin (0.69).
5. The lesson carries straight over to the main project: a detector learns the fakes and cameras it was trained on.

## Notebooks

| notebook | what it teaches | runs |
|---|---|---|
| [`01_the_challenge`](notebooks/01_the_challenge.ipynb) | how a face swap is made, the fake-minus-original map that shows exactly where the manipulation is, log loss by worked examples, the public/private shake-up, the top five side by side, a metadata leak measured on the sample | CPU, minutes |
| [`02_mini_winner`](notebooks/02_mini_winner.ipynb) | three levels of leakage measured on one model, fine-tuning with and without landmark blackout, six frame-to-video aggregation rules, Grad-CAM tested against the true swap region | Apple MPS / GPU, ~30 min |
| [`03_winner_and_beyond`](notebooks/03_winner_and_beyond.ipynb) | the real 1st-place EfficientNet-B7 on the sample, its Grad-CAM against the swap, and whether it catches fully generated people (Sora, Kling, ModelScope, CogVideo, SVD) | Apple MPS / GPU, ~20 min |
| [`04_ffpp_celebdf`](notebooks/04_ffpp_celebdf.ipynb) | FaceForensics++: one person and five fakes side by side, where each method changes the pixels, the DFDC winner per method at c23 and c40, Celeb-DF v2, and one honest submission file for the FF++ hidden benchmark | Apple MPS / GPU, about 30 min (FF++ and Celeb-DF downloads need the authors' forms) |
| [`05_pulse`](notebooks/05_pulse.ipynb) | Does a deepfake have a pulse? rPPG (POS) from the face's colour, a toy, a written-in pulse as positive control, real vs fake on 600 FF++ videos, and an H.264 CRF ladder | CPU, about 50 min (cached after the first run) |
| [`06_laundering`](notebooks/06_laundering.ipynb) | Laundering: nine re-encodings (CRF 30/40, 360p, 240p, blur, a messenger forward, two forwards, a screen capture) on FF++ swaps, and the DFDC winner's AUC and catch rate after each | Apple MPS / GPU, about 40 min |

Background: [`docs/winners.md`](docs/winners.md) has every number about the competition with its source (paper, Meta's blog, the winners' code and write-ups); unverified points are marked.
Diagrams: [`docs/diagrams/`](docs/diagrams/) ([face swap](docs/diagrams/face_swap.png), [1st-place pipeline](docs/diagrams/winner_pipeline.png), [leakage](docs/diagrams/leakage.png), [FF++ method families](docs/diagrams/ffpp_methods.png)).

![1st place pipeline](docs/diagrams/winner_pipeline.png)

## The top five in one table

| place | team | private log loss | public rank | core idea |
|---|---|---|---|---|
| 1 | Selim Seferbekov | 0.42798 | 4 | EfficientNet-B7 on face crops, black out eyes / nose / mouth, "confident" frame averaging |
| 2 | \WM/ | 0.42842 | 37 | Xception + WS-DAN: learned attention decides which face part to crop or drop |
| 3 | NtechLab | 0.43452 | 6 | mixup of each fake with its own original (label = amount of fake), 3D conv over 7 frames |
| 4 | Eighteen years old | 0.43476 | 10 | 7 image models + 4 SlowFast video models, thresholded score fusion |
| 5 | The Medics | 0.43711 | 17 | seven 3D CNNs on face tracks + one 2D CNN, plain mean |

Sources: Kaggle leaderboard (CLI), Meta's results post, the winners' repositories; see `docs/winners.md`.

## Lessons learnt

### Measured in notebook 02 (400-video sample, B0 at 224 px, 2026-11-21)

All AUCs are video-level, with 95% cluster-bootstrap CIs; 77 real videos, so the CIs are wide.

| what | AUC [95% CI] | log loss |
|---|---|---|
| frozen B0 + logistic, **split by frame** (leaky) | 0.991 [0.983, 0.997] | 0.185 |
| frozen B0 + logistic, split by video | 0.824 [0.767, 0.873] | 0.417 |
| frozen B0 + logistic, **split by original** (honest) | 0.839 [0.778, 0.892] | 0.392 |
| fine-tuned B0, plain | 0.951 [0.919, 0.979] | 0.197 |
| fine-tuned B0, + landmark blackout | 0.944 [0.908, 0.975] | 0.214 |

* **The leak is worth 0.15 AUC.** Splitting by frame lets the same video sit on both sides, and the score jumps from 0.84 to 0.99.
  At this size, splitting by video and splitting by original give the same answer (their CIs overlap).
* **Fine-tuning helps; blackout does not, at this size.** Fine-tuning lifts AUC from 0.84 to 0.95. Blackout is 0.007 lower, well inside the CI: 400 videos are not enough to over-fit to one cue, so the trick that fights it has nothing to fight.
* **Aggregation moves log loss, not AUC.** Six rules on the same frame scores: AUC 0.942 to 0.948, log loss 0.214 to 0.281. "Max" is worst (0.281): it trusts the single most confident frame.
* **Grad-CAM passes both checks, moderately.** On 116 fake frames with a known swap map, a median 43% of the CAM heat lands on the 20% most-changed pixels (20% = no attention to the swap). With randomised last-layer weights it drops to 26%, and the two maps barely correlate (median r = 0.11).

### Measured in notebook 03 (the real 1st-place B7, seed 111, 2026-11-21)

| test | result |
|---|---|
| winner on the 400 sample videos (probably inside its training data: an upper bound) | AUC 0.998, log loss 0.073 |
| Grad-CAM heat on the 20% most-changed pixels, 116 fake frames | median **63%** (randomised weights: 16%; blind model: 20%) |
| generated people, GenVidBench (ModelScope, CogVideo, SVD), 14 clips with a face | AUC 0.593 [0.40, 0.78] |
| generated people, Kling, 31 clips | AUC 0.577 [0.44, 0.72] |
| generated people, Sora, 19 clips | AUC **0.465** [0.32, 0.61] |
| real web clips (Vript) called fake at P > 0.5 | **41%** of 63 |

* **The winner looks at the swap.** 63% of its Grad-CAM heat lands on the most-changed 20% of pixels, against 43% for our small B0 in notebook 02, and the randomised copy drops to 16%.
* **It does not catch generated people.** Every generated set's CI contains 0.5. It learned face-swap artefacts; a face generated from nothing has no swap border.
* **It fails on real web video.** 41% of real Vript clips score above 0.5: the DFDC private-set failure, reproduced on new data.
* Caveat: the face detector also fires on non-faces in some generated clips (one Sora "face" in the gallery is a torso). Real Vript faces are not shown; they are private people.

1. **Leakage first.** A fake shares actor, room and camera with its original. Split by original, never by frame or by video.
2. **Crop to what changed.** The manipulation lives in the face box; everything else is the original's pixels.
3. **Take the easy cue away.** All five winners removed or blended part of the face during training: landmark blackout, attention dropping, CutMix, mixup with the original.
4. **Log loss rewards honest confidence.** One "certain and wrong" answer costs as much as about 90 "not sure" answers; clip or smooth.
5. **Aggregation is part of the model.** How frame scores become a video score changes log loss more than it changes AUC.
6. **Temporal models gave little.** The winner was frame-by-frame; two of five teams found LSTMs failed; 3D convolutions helped slightly.
7. **A familiar test set flatters.** 0.198 on DFDC-style fakes, 0.66 on real internet video, for the same model.
8. **Check the file, not just the pixels.** A header field leaked the label on the sample data.
9. **Test your explanations.** A heatmap is evidence only if it lands on the known manipulated pixels and differs from a randomised model's map.
10. **Model files are code.** The winner's checkpoint is a pickle; it is inspected and loaded weights-only.

## Running it

```bash
# once: accept the competition rules on kaggle.com, then
kaggle competitions download -c deepfake-detection-challenge -p data/dfdc
mkdir -p data/dfdc/x && bsdtar -xf data/dfdc/deepfake-detection-challenge.zip -C data/dfdc/x
curl -L -o data/dfdc/models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
uv pip install -p .venv/bin/python -e ".[dfdc]"          # adds timm for the winner's B7

python scripts/build_notebooks.py 01 --dir dfdc/notebooks --execute                 # QUICK by default
PVD_QUICK=0 python scripts/build_notebooks.py --dir dfdc/notebooks --execute        # full
```

The winner's weights (267 MB, one of seven seeds) download on first use from the author's GitHub release (MIT licence).
Notebook 03 section 3 needs the main project's clips (`python -m pvd.download all`, then notebook 05's manifest).

Code: `src/pvd/dfdc.py` (face detection with OpenCV YuNet, crops, landmark blackout, the winners' aggregation rules, the safe winner loader).

## Data and terms

The DFDC sample videos come from Kaggle after accepting the competition rules; the actors consented to appearing in a deepfake dataset.
Face images appear in the notebooks for teaching; nothing here is used to create manipulated media.

### Measured in notebook 04 (FaceForensics++ and Celeb-DF, the same winner B7 unchanged, 2026-11-21)

100 FF++ target videos per method (each with its original), 16 face crops per video; AUC vs the 100 originals with 95% CIs over target videos.

| FF++ method | family | AUC c23 | AUC c40 | share of face crop changed |
|---|---|---|---|---|
| Deepfakes | identity swap | **0.969** [0.94, 0.99] | 0.892 | 11.1% |
| FaceSwap | identity swap | 0.937 [0.90, 0.97] | 0.875 | 11.4% |
| FaceShifter | identity swap | 0.769 [0.70, 0.83] | (not downloaded) | 10.9% |
| NeuralTextures | re-enactment | 0.567 [0.48, 0.64] | 0.509 | 4.0% |
| Face2Face | re-enactment | **0.537** [0.45, 0.62] | 0.509 | 5.7% |
| Celeb-DF v2 test (518 videos) | identity swap | **0.960** [0.94, 0.98] | | |

* **The winner is a face-swap detector.** It catches swaps and is at chance on expression re-enactment, where the person keeps their own face. Across the five methods, AUC follows the share of pixels changed (rank correlation 0.80, five points).
* **Re-enactment is hard because it changes little, not because it changes only the mouth.** Every method puts 2.5 to 4 times its area share of the difference in the mouth box; re-enactment simply changes half as many pixels.
* **Compression hurts the swaps most:** c23 to c40 costs 0.06 to 0.08 AUC on the swaps; the re-enactments were already near chance.
* **Celeb-DF is not harder for this model** (0.960): it was built to be harder for FF++-trained detectors, and its fakes are identity swaps, which DFDC trained the winner on.
* **The metric picks the threshold.** Choosing the benchmark threshold by the mean of five per-class accuracies (four fake methods, one real) gives 0.0078 and calls 99.5% of real videos fake. Balanced real/fake accuracy gives 0.24 (86.5% of real videos kept, 53% of fakes caught). The submission file uses the balanced rule; it is written to `outputs/dfdc04/` and **not submitted**: the result would go public under a name, so that is the user's decision.

### Measured in notebook 06 (laundering, 40 FF++ targets, 2026-11-21)

* **AUC mostly survives an ordinary re-upload:** Deepfakes 0.90-0.94 after CRF 30, 360p, 240p, messenger, two forwards or screen capture (clean 0.950); FaceSwap 0.85-0.92 (clean 0.966).
* **CRF 40 and blur hurt most:** FaceSwap 0.846 and 0.791 (clean 0.966).
* **The fixed threshold breaks first.** At 0.5, clean swaps are caught 90%; after one messenger forward 78% / 75% (Deepfakes / FaceSwap), after CRF 40 65% / 50%. Set thresholds on real files that went through the same channel.
* **Blur moves the reals:** 32.5% of real videos called fake (clean 10%).

### Measured in notebook 05 (rPPG on FaceForensics++ c23, 100 targets, 2026-11-21)

* **The pipeline finds a pulse that is there.** A 72 bpm pulse written into real faces (lossless) is found in 20/20 videos at 1.0 grey level, 15/20 at 0.5, 9/20 at 0.3, and at 0.2 or less no more often than with nothing written (2-3/20).
* **Real FF++ faces carry no measurable pulse.** Face SNR −4.3 dB against −4.5 dB for a background patch; the face beats the wall in 45% of real videos. "Plausible" heart rates (50-110 bpm) appear on 76% of real faces and on 79% of their backgrounds.
* **So "no pulse" does not detect fakes here.** Face SNR as a score: AUC 0.47-0.50 for four methods (CIs include 0.5); Deepfakes 0.405 (0.33-0.48), the fakes have *more* periodic colour change than the originals. Cause: HYPOTHESIS (frame-by-frame swap flicker), not checked.
* **Compression is not the reason.** A 0.5 grey-level pulse survives CRF 18 and 23 (17/20) and fades at CRF 30/35/40 (12, 8, 4 of 20). The natural pulse is below about 0.3 grey levels already in these sources.
