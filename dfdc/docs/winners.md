# Kaggle Deepfake Detection Challenge (DFDC): what the top solutions did

Compiled 2026-11-21 from sources opened in this session.
Every claim has a source in the "Sources" section at the end.
Anything I could not verify is marked **UNVERIFIED**.
Anything that is my own arithmetic or inference is marked **MY CALCULATION** or **HYPOTHESIS**.
Where I read code, I say "per code" and name the file.

Source keys used below:

- [PAPER] Dolhansky et al., "The DeepFake Detection Challenge (DFDC) Dataset", arXiv 2006.07397v4 (PDF read in full).
- [META] Meta AI blog, "Deepfake Detection Challenge results", 2020-06-12.
- [KAGGLE-API] Output of the `kaggle` CLI run on 2026-11-21 (competition list, leaderboard, file list).
- [SEL] https://github.com/selimsef/dfdc_deepfake_challenge (README and code).
- [WM-README], [WM-PDF] https://github.com/cuihaoleo/kaggle-dfdc (README, `Model_Summary.pdf`, code).
- [NTECH] https://github.com/NTech-Lab/deepfake-detection-challenge (README and `predict.py`).
- [RF] https://github.com/Siyu-C/RobustForensics (README and `inference/ensemble-align-face2-frame-all-rob-policy-flip.py`).
- [MEDICS] https://github.com/jphdotam/DFDC (README, `entry_points.md`, `DFDC Model summary.pdf`).

## 1. The competition

### Task and metric

- Task: for each test video, output the probability that it is a fake. [KAGGLE-API sample_submission.csv; GIST]
- Ranking metric: log loss. [PAPER section 4]
- The paper says log loss was chosen because the weighted precision/recall metric "can be extremely small and somewhat noisy" and only a relative ranking was needed. [PAPER section 4]
- It was a code competition: Kaggle re-ran the submitted notebooks on hidden test sets. [GIST]
- Participants could use external data only if it was available to all and complied with the rules. [PAPER section 6; Synced]
- Hosted by Facebook (now Meta) with AWS, Microsoft, Partnership on AI and academics. [META; PAPER]
  The exact list of co-hosts is from my memory of the launch. **UNVERIFIED** in the sources I opened beyond "Facebook, Kaggle".
- Total prize pool: USD 1,000,000. [META; KAGGLE-API reward field "1,000,000 Usd"]
- Deadline recorded by Kaggle: 2020-04-23 22:17 UTC. [KAGGLE-API]
- Team count: Kaggle reports 2,265 teams. [KAGGLE-API teamCount]
  The paper says "2,114 teams participated" and Meta says 2,114 participants submitted 35,109 models. [PAPER 6.1; META]
  These numbers disagree and I could not reconcile them.

### Data size and who is in it

All numbers are from [PAPER] unless stated.

- Source footage: 3,426 paid actors, 48,190 videos, average 68.8 s, 38.4 days of footage, over 25 TB raw, mostly 1080p.
- All actors agreed to appear in a ML dataset and to have their faces manipulated.
- Only 960 of the roughly 3,500 identities were used in the released dataset (section 7).
- Table 1 of the paper: 128,154 total videos, 104,500 unique fakes, 960 subjects, 8 methods.
- Training set: 119,154 ten-second clips, 486 subjects, 100,000 of them fake (83.9% fake). No augmentation applied.
- Public test set (called "validation" in the paper): 4,000 clips, 50% fake, 214 subjects not in training. About 79% of videos augmented.
- Private test set: 10,000 clips, 50% fake.

The Kaggle `test_videos` folder is only 400 videos. Per a copy of the old data page, those were a "public validation" set; the public leaderboard test set was hidden. [GIST]

### How the fakes were made

- A fake is the target video with the source person's face swapped in.
  The paper says the result is "a video identical to the target video, but with the source identity".
  So every fake has an original (the target video) that is pixel-identical outside the face region. [PAPER 3.2]
- `metadata.json` in each training part has `filename`, `label`, `original` (for fakes), `split`. [GIST]
  I checked the sample file: `train_sample_videos/metadata.json` has 323 FAKE and 77 REAL, and the fakes point to 209 distinct originals. [MY CALCULATION from the file downloaded with the Kaggle CLI]
- Methods (all from [PAPER] sections 3.2 and 3.5):
  - DFAE: a shared-encoder, two-decoder autoencoder (DeepFaceLab style). Most fakes use this, to mirror public deepfakes.
  - MM/NN face swap (nearest neighbour on landmarks).
  - NTH (Neural Talking Heads).
  - FSGAN.
  - StyleGAN-based method: only in the public test set, not in training and not in the DFDC half of the private set.
  - Plus refinement (sharpening) and audio swaps.
- Pairs were chosen between visually similar people. 6,683 pairwise models were trained on over 800 GPUs, about 18 GPU-years. [PAPER 3.3]
- Training set methods: DFAE, MM/NN, NTH, FSGAN. [PAPER 3.5]

### Augmentations applied to test videos

[PAPER 3.6]

- About 70% of videos got an "augmenter": blur, brightness, contrast, frame-rate change, grayscale, horizontal flip, audio removal, noise, encoding quality, resolution, rotation.
- About 30% got a "distractor": moving text, shapes, dots, overlaid images, overlaid faces from the dataset, and face filters (dog, flower crown).
- Present in the public test set: text, shapes and faces distractors only. Grayscale existed only in the private set.
- Present only in the private set: dog filter, flower crown filter, grayscale.
- A "Deepfake YouTube channel logo" distractor was applied only to real videos, to catch models that overfit to YouTube data (which the rules disallowed).

### Public versus private test set

[PAPER 3.5 and 6]

- Public test set: only DFDC videos, subjects never seen in training, plus the StyleGAN method not in training.
- Private test set: half "DFDC-like" (260 new subjects, same methods except StyleGAN, 79% augmented, with new augmentations) and half organic content found on the internet.
- The organic half contained real videos, "some of which were Deepfakes".
- Meta calls the private set the "black box" set. It "mixed internet content with newly created videos". [META]
- Meta says it matched the real/fake split of the public set. [META]
- After the competition, Meta released the DFDC-like half of the private set as the final test set. [PAPER 3.5]

### Shake-up between public and private leaderboard

- Winners 2 to 5 sat at 37th, 6th, 10th and 17th on the public leaderboard. [META]
  So: \WM/ 37th, NtechLab 6th, Eighteen years old 10th, The Medics 17th. (Mapping per the order Meta lists; consistent with the final order in [KAGGLE-API].)
- The winner, Selim Seferbekov, was 4th on the public leaderboard. [META]
- Best public-leaderboard accuracy: 82.56%. Winner's accuracy on the black-box set: 65.18%. No participant reached 70% on the black-box set. [META]
- 60% of private-set submissions had log loss at or below 0.69, which is roughly what a constant 0.5 prediction scores. [PAPER 6.1]
  So many submissions did nothing useful.
- Example gap for one team: \WM/ public 0.28680, private 0.42842. [WM-README]
- I could not get the full public leaderboard table. Public scores of the other top teams: **UNVERIFIED**.

### Prize and eligibility issues (verified, with caveats)

- Facebook researchers entered but were not prize-eligible. Their final submission also did not appear on the final leaderboard because of run-time issues. [META]
- The team "All Faces Are Real" (five people) had the best private score before disqualification: 0.42320 versus 0.42798 for Seferbekov. [The Register]
- Reason: it used external data (about 50,000 Flickr images from an Nvidia-compiled dataset and about 16 Creative Commons YouTube videos). [The Register]
  Facebook said some of it "clearly appears to infringe third party rights" even though it was labelled CC-BY. [Synced]
  The rule cited, per The Register: "you must have all permissions and rights from the individual depicted".
  The team said it met the "available to all participants" external-data rule and failed only the Winning Submission Documentation rule. [Synced]
- Outcome: the team dropped to seventh place and "narrowly missed" prize money. [The Register]
  The current Kaggle leaderboard shows "All Faces Are Real" at 7th with 0.44531, not 0.42320. [KAGGLE-API]
  Why the score changed (e.g. a re-run without external data): **UNVERIFIED**. I did not find a statement.
- Synced quotes Facebook as saying "the top two teams in the preliminary standings used external data sources". Which second team was affected: **UNVERIFIED**. The article does not name one.
- Top prize reported as USD 500,000, going to Seferbekov. [The Register]
  Prize amounts for places 2 to 5: **UNVERIFIED**.
- Kaggle's Julia Elliott said some content was mis-licensed and that the rule could have been stated more clearly; she wrote "We absolutely could have done better." [The Register]
- Public backlash existed (fast.ai forum, Synced). Facebook's Christian Canton showed the disqualified team's score in a CVPR 2020 slide, then called it a "typo" and corrected the slide. [The Register]

### Final private leaderboard (current Kaggle API, 2026-11-21)

| Rank | Team | Private log loss |
|---|---|---|
| 1 | Selim Seferbekov | 0.42798 |
| 2 | \WM/ | 0.42842 |
| 3 | NtechLab | 0.43452 |
| 4 | Eighteen years old | 0.43476 |
| 5 | The Medics | 0.43711 |
| 6 | Konstantin Simonchik | 0.44289 |
| 7 | All Faces Are Real | 0.44531 |
| 8 | ID R&D | 0.44837 |

Source: [KAGGLE-API]. The paper's Table 2 gives the same scores for ranks 1 to 5 to four decimals.

## 2. The top five solutions

Cross-check: the paper describes the top five in one paragraph (section 6.2).
It lists these code links: Seferbekov, WM, NTechLab, Eighteen Years Old (RobustForensics), The Medics (jphdotam/DFDC). [PAPER references 4, 11, 24, 25, 34]

### 2.1 First: Selim Seferbekov (solo)

- Private 0.42798. Public: 4th place on the public board [META]; public score **UNVERIFIED**.
- Code and write-up: https://github.com/selimsef/dfdc_deepfake_challenge (MIT).
- Kaggle discussion post: not opened (Kaggle pages did not render in my fetch tool). **UNVERIFIED**.

Facts, from [SEL] README unless marked "per code".

- Approach: frame-by-frame classification. "Other complex things did not work so well on public leaderboard."
- Face detector: MTCNN (facenet-pytorch), chosen "due to kernel time limits". The author says S3FD would be better, but the open PyTorch versions had no license.
- Detector input scale depends on the video's wider side: 2x if under 300 px, none for 300 to 1000, 0.5x above 1000, 0.33x above 1900.
- Frames per video at inference: 32, evenly spaced (per code: `np.linspace` in `kernel_utils.py`, `frames_per_video = 32` in `predict_folder.py`).
- Training frames (per code, `preprocessing/generate_folds.py`): every 10th frame up to frame 320, two face slots per frame.
- Crop margin: training crops add 30% of the face size on each side. At inference the Kaggle code pads one third of the box size per side (`p_h = h // 3`, per code in `kernel_utils.py`). The README does not mention this 30% versus 33% difference.
- Resolution: 380x380 (EfficientNet-B4's native size); kept for B7 because of memory. Isotropic resize plus padding to a square.
- Backbone: EfficientNet-B7 with Noisy Student ImageNet weights (`tf_efficientnet_b7_ns`). The author found EfficientNets clearly better than other encoders.
- Ensemble: the README says "training 5 B7 models with different seeds" in `train.sh`.
  The shipped `predict_submission.sh` loads 7 B7 checkpoints (seeds 111, 555, 777 twice, 888 twice, 999). The README does not explain the difference between 5 and 7. [per code]
- Leakage control (per code, `preprocessing/generate_folds.py`):
  - Folds are made by DFDC training part number (16 splits over 50 parts; parts 0 to 2 are the holdout).
  - The script asserts that a fake and its original are in the same fold ("original video and fake have leak").
  - Real and fake rows of one pair share the same `original` id.
  - README: only 400 videos are needed for validation.
- Original/fake handling: face boxes are detected on the real videos only, and those boxes are reused to crop the fakes. [README step 2]
- Landmarks and SSIM diff masks (real versus fake frame) are precomputed for augmentation. [README steps 3 and 4]
- Augmentations (README, with code listing):
  - Albumentations: JPEG compression (quality 60 to 100), Gaussian noise, Gaussian blur, horizontal flip, three isotropic-resize variants, padding, brightness/contrast or FancyPCA or hue-saturation (p 0.7), ToGray (p 0.2), shift/scale/rotate.
  - "Cutout like augmentations (dropping artefacts and parts of face)" and GridMask-style dropout.
  - Landmark-based dropout (per code, `training/datasets/classifier_dataset.py`): with probability 0.7, if landmarks from the original video exist, `remove_landmark` blacks out the eyes with probability 0.5, else the mouth with 0.5, else the nose with 0.5.
    Otherwise there is a 0.2 chance of blacking out the face convex hull and a 0.1 chance of masking parts of the SSIM-diff region (fakes only if enough diff pixels remain).
  - A `blend_original` helper blends the original face over a fake (per code; I did not trace whether it is active in the final recipe).
- Loss and labels (per code and `train.sh`):
  - Plain binary cross-entropy (`configs/b7.json`), SGD with Nesterov, lr 0.01, batch size 12, 40 epochs of 2,500 batches, poly schedule, fp16.
  - Label smoothing 0.01 (labels clipped to [0.01, 0.99]).
  - Real loss and fake loss are computed separately inside each batch.
  - Real frames are oversampled by default (`oversample_real=True`).
  - The author warns that some fake-labeled crops are not actually fake because the face detector failed, so larger batches may help with SyncBN.
- Aggregation (README, identical in `kernel_utils.py`): per model, per video, the "confident strategy":

```python
def confident_strategy(pred, t=0.8):
    pred = np.array(pred)
    sz = len(pred)
    fakes = np.count_nonzero(pred > t)
    if fakes > sz // 2.5 and fakes > 11:
        return np.mean(pred[pred > t])
    elif np.count_nonzero(pred < 0.2) > 0.9 * sz:
        return np.mean(pred[pred < 0.2])
    else:
        return np.mean(pred)
```

  The author reports 0.25 to 0.22 on the public leaderboard for a solo B5 model.
  Final video score = plain mean over the models' confident-strategy outputs (per code).
- Probability clipping: none in the inference code I read. On any exception the video gets 0.5 (per code).
- Temporal: none. Frame-by-frame only.
- Inference time: the paper says submissions had 90 hours for 10,000 videos on one V100, most finishing in 10 hours. [PAPER 6.2] Seferbekov's own runtime: **UNVERIFIED**.
- What did not work: only the general statement quoted above. **No other failures documented** in the README.
- Hardware: 4x Titan V. [README]
- A Russian news article quotes him saying future detectors should focus on inter-frame transitions. [Habr, secondary source]

### 2.2 Second: \WM/ (Hanqing Zhao, Hao Cui, Wenbo Zhou; USTC, Hefei)

- Private 0.42842, public 0.28680. [WM-README]
- Code: https://github.com/cuihaoleo/kaggle-dfdc (MIT, repo archived). Write-up: `Model_Summary.pdf` in the repo.
- The PDF header says "4th place". The final board has them second. **HYPOTHESIS**: the PDF was written before the disqualification reshuffle.

Facts, from [WM-PDF] unless marked "per code".

- Face detector: RetinaFace (ResNet50, from biubug6/Pytorch_Retinaface); alignment code from insightface (`norm_crop` with 5 landmarks).
- Only the largest face per frame is used. Aligned faces are saved at 320x320.
- Frames per video: at inference every 10th frame (`frame_skip=9`) with at most 25 faces per video (`face_limit=25`) (per code, `submission.py`). Training: all frames are extracted. Each epoch samples 20 of the 240 saved frames per video, shifted by epoch number (per code, `dfdc_dataset.py`).
- Model input at inference (per code): 299 for Xception, 300 for the EfficientNet-b3 WS-DAN branch.
- Backbones: Xception classifier, WS-DAN with Xception, WS-DAN with EfficientNet-b3.
- WS-DAN is "weakly supervised data augmentation network" from fine-grained classification. It makes attention maps and does attention cropping and attention dropping.
  This is their equivalent of face-part dropout: the dropped part is chosen by learned attention, not by landmarks.
  They added dropout on the feature matrix because some attention heads sat at image edges ("cheat for attention dropping"), and they multiplied feature centres by 2 after each epoch.
- Other augmentation: horizontal flip, Gaussian/ISO noise, motion/Gaussian blur, hue-saturation, brightness/contrast, sharpen/emboss, sepia. Chosen "intuitively with no much special consideration".
- Training data and leakage handling: **UNVERIFIED**. The summary does not describe how originals and fakes were split. `dfdc.json` defines train/valid/test lists, but I did not check how they were built.
  Each epoch balances fake to real by sub-sampling fakes to the number of reals (per code).
- Loss and label tricks: two-class output (softmax). WS-DAN loss parameters were retuned. No label smoothing mentioned.
- Aggregation: mean of per-frame probabilities.
  Per-frame ensemble weights: 0.7 WS-DAN Xception, 0.1 WS-DAN EfficientNet-b3, 0.2 Xception (PDF and `submission.py` agree: `0.2*o1 + 0.7*o2 + 0.1*o3`).
- Probability clipping: none seen in `submission.py` (searched for clip). Default score 0.5 if no face (per code).
- Temporal: tried CNN-LSTM with optical flow at the start, "the results were very bad", then abandoned.
- Time: about 40 minutes for 400 videos locally (about 6 s per video). About 1 week on 4 to 6 GPUs for a WS-DAN model, about 1 day for an Xception. [PDF]
- Said not to work or not to help:
  - CNN-LSTM with optical flow.
  - Doubling Xception width: harder to converge, no better.
  - Training longer improved local CV but not the leaderboard.
  - The WS-DAN EfficientNet-b3 branch was "semi-finished" at the deadline.
- Public/private gap: local CV log loss 0.10 to 0.15, public LB 0.35 to 0.38 before WS-DAN, 0.30 with WS-DAN, 0.2868 final, private 0.4284. [PDF; README]

### 2.3 Third: NtechLab (team)

- Private 0.43452. [NTECH] Public rank 6th [META]; public score **UNVERIFIED**.
- Code: https://github.com/NTech-Lab/deepfake-detection-challenge (Apache-2.0). Kaggle write-up: not opened (forum links in the README are to the external-data thread only).

Facts, from [NTECH] README and `predict.py` unless marked.

- Face detector: DSFD (WIDERFace, ResNet-152). Detector runs every 3rd frame of a video decoded at about 15 fps, with IoU tracking to build face tracks (per code).
- Crop: bounding box times 1.5 (`VIDEO_MODEL_BBOX_MULT = 1.5`).
- Input resolution: 224x192 (height x width). Most faces in the data are small.
- Frames: face models read every 2nd track frame, half of the frames flipped. The sequence model reads 7 frames, 1/15 s apart (14 detector frames per start step) (per code).
- Backbones: EfficientNet-B7 Noisy Student only. ResNet, ResNeXt and SE-ResNeXt were worse.
- Ensemble: three models. Two frame-by-frame models (different crop size and augmentation) and one sequence model.
- Temporal: a 3D convolution (kernel 3x1x1) added to each EfficientNet block, 7-frame input. It "worked slightly better than similar frame-by-frame model".
- Training data handling: short 50-frame cropped tracks (1.5x face area) saved as PNG, re-encoded with ffmpeg at each iteration with random FPS (15 to 30), scale (0.25 to 1.0), CRF (17 to 40), tune option. Motivated by the augmentations the paper's preview dataset described.
  How train and validation were split by identity or original: **UNVERIFIED**.
- Key trick: mixup on aligned real-fake pairs.
  For each fake, take the real face from the original video with the same box and frame, and blend: `input = (1 - target) * real + target * fake`, with `target ~ Beta(0.5, 0.5)`.
  The label is the same `target`. Because the background is the same in both, the model must look at the face.
  The README says models overfit in 2 to 3 epochs before this.
- Other augmentations: AutoAugment, Random Erasing, random crops, horizontal flips. Real and fake in a pair get the same augmentation. Frames in a clip get the same augmentation.
- Aggregation (per code, exact):
  - For each track probability p, with d = p - 0.5: `p' = clip(0.5 + sign(d) * |d|^0.65, 0.01, 0.99)`.
    This sharpens the mixup-uncertain outputs. The README shows it as an image.
  - Weights `w = |d| + 1e-4`, so predictions near 0.5 count less.
  - Video score = `sum(p' * w) / sum(w)` over all frame and sequence predictions.
  - If no frames or no tracks: 0.5.
- Probability clipping: yes, [0.01, 0.99] as above.
- Hardware and time: 8x V100 32 GB, about 5 days for preprocessing and training. Inference time **UNVERIFIED** (not reported).
- External data: none besides pretrained weights (DSFD and Noisy Student EfficientNet-B7).
- What did not work: the README names only the weaker backbones. **No other failures documented.**

### 2.4 Fourth: Eighteen years old ("RobustForensics")

- Private 0.43476. [KAGGLE-API] Public rank 10th [META]; public score **UNVERIFIED**.
- Team: the paper credits Jing Shao, Huafeng Shi, Zhenfei Yin, Zheng Fang, Guojun Yin, Siyu Chen, Ning Ning, Yu Liu. [PAPER ref 25]
  A Russian article says the team is from Hong Kong. [Habr] Affiliation: **UNVERIFIED**.
- Code: https://github.com/Siyu-C/RobustForensics (MIT). Kaggle write-up: not opened.
- The README is short. Most details below come from reading `inference/ensemble-align-face2-frame-all-rob-policy-flip.py`, so they describe the submitted inference code, not the authors' explanation.

Facts.

- Face detector: RetinaFace. Training uses RetinaFace on every extracted frame, then IoU tracking and face-size alignment (`save_aligned_faces.py`). [README]
  At inference a MobileNet-0.25 RetinaFace is used (`mobilenet0.25_Final.pth`), run on frames resized to short side 400 (per code).
- Frames: 160 evenly spaced frames per video (`frame_nums = 160`). Image models then take up to about 35 frames per face track (per code).
- Faces are cropped as a square per track at the largest face size in the track, resized to 256x256 and 299x299 (per code). Margin: **UNVERIFIED** (not traced).
- Ensemble (per code and `train.sh`): 11 models.
  - 4 SlowFast-50 video models (3D CNN on the face tube, 256x256 input; one is "16x8"; one trained on train plus val; one with no augmentation config exists in the repo).
  - 7 image models: Xception, EfficientNet-B3, ResNet-34, EfficientNet-B1 (three variants: normal, all data, long all data), EfficientNet-B0.
  - Per the paper: "an ensemble of frame and video models, including EfficientNet, Xception, ResNet, and a SlowFast video-based network" plus "a score fusion strategy specifically for the DFDC". [PAPER 6.2]
  - README says: 7 image-based models and 4 video-based models. This matches the code.
- Augmentation and training details: **UNVERIFIED** (configs not read). Training used Slurm with 8 GPUs per image model and 16 per video model. [README]
- Leakage handling: **UNVERIFIED**. Data lists include names like `val_30-39_*`, which I read as "validate on parts 30 to 39" but did not confirm. **HYPOTHESIS**.
- Aggregation (per code, "rob policy"):
  - Image models, per face track: take frame scores; if more than 70% of frames are above 0.85, use the mean of those; if more than 70% are below 0.15, use the mean of those; else the mean.
    Then across faces: use the maximum score if the max is above 0.9, or if all faces are above 0.6; use the minimum if all faces are below 0.4; else the mean. This is the opposite of the "fakest face does not help" finding in the Medics repo.
  - Some image models also apply a squeeze `(s - 0.5) * 0.96 + 0.5` when `s >= 0.98` or `s <= 0.02` (the `isScale` flag; used for EfficientNet-B3 and ResNet-34).
  - SlowFast models use the same across-face rule on one score per tube.
  - Final: weighted mean of models. Weights are 0.4 split over the video models as 10:8:4:8 and 0.6 split over the image models as 10:6:4:10:8:8:7 (Xception, B3, ResNet-34, B1, B1-long, B1-short, B0). Within each group, the same "more than 70% above 0.8 or below 0.2" rule is applied before the weighted mean.
  - Invalid scores are -1 and are dropped; if everything fails the score is 0.5.
- Clipping: only the squeeze above. No hard clip found.
- Temporal: SlowFast video models are part of the ensemble. Whether they helped alone: **UNVERIFIED**.
- What did not work: **UNVERIFIED** (the README has no such section).
- Time: **UNVERIFIED**.

### 2.5 Fifth: The Medics (James Howard and Ian Pan)

- Private 0.43711. [KAGGLE-API; MEDICS PDF] Public rank 17th [META]. The README quotes a public score of 0.253 for the ensemble during the competition; the final public score is **UNVERIFIED**.
- Code: https://github.com/jphdotam/DFDC (MIT). Write-ups: README and `DFDC Model summary.pdf`. Public notebook: https://www.kaggle.com/code/vaillant/dfdc-3d-2d-inc-cutmix-with-3d-model-fix.

Facts, from [MEDICS] README and PDF.

- This is the one top-five solution built mainly on 3D CNNs. Most others were frame-by-frame 2D.
- Face detector: MTCNN on every 10th frame. Boxes set a mask in a 3D (x, y, time) array. Overlapping faces over time form one face track. A box that covers the face over the whole track is cut out as a short MP4 including every frame.
  Tracks must last at least 30 frames, up to 100 (time limit). Training chunks are 64 frames.
  The authors say this also greatly reduced false-positive faces.
- Crop and margin: tight track box. 3D training videos were about 250,000 MP4 files, at least 64 frames, 256x256. Margin value: **UNVERIFIED**.
- Resolution: 3D models at 224x224 and 112x112.
- Backbones (8 models): seven 3D CNNs (I3D, 3D ResNet-34, MC3, R2+1D; Kinetics pretrained; 2 resolutions) and one 2D SE-ResNeXt50 (ImageNet pretrained). Xception and EfficientNet were tried for 2D but not used.
- Training data handling: real videos only were analysed for boxes, and "fake videos use the ROIs from their corresponding real partner". [entry_points.md]
  Train/validation split by original or identity: **UNVERIFIED**.
- Augmentation: Gaussian blur and noise, brightness and contrast, random resized crop, horizontal flip. CutMix (a 3D CutMix by Ian Pan) in two 3D models and the 2D model. Horizontal-flip test-time augmentation.
  Spatial augmentation hurt the early 3D models ("so disruptive that the model struggled to tell real apart from fake").
  There is no landmark-based face-part dropout in this solution.
- Loss: categorical cross-entropy (2 outputs) for the 3D models, because I3D needs one kernel per class; binary cross-entropy for the 2D model. AdamW (sometimes Adam or Ranger), 1-cycle schedule.
- Aggregation: predictions across faces are averaged. A "fakest face" rule was tried and did not help. Across models: a simple equal-weight ensemble. They submitted two ensembles (equal weights and weights chosen from public LB) and the equally weighted one did better. [PDF]
- Clipping: **UNVERIFIED**.
- Time: forward pass just under 6 s per video on average. The 8-model notebook ran 400 videos in about 45 minutes through Kaggle's notebook interface. Preprocessing about 1 s per video. [PDF]
- Temporal findings:
  - 3D CNNs "did much better" than time-distributed CNN-to-RNN models in their hands (which "overfitted with ease"). [PDF]
  - The README says CNN to RNN "did work a little, but not enough to use".
  - The paper says the 3D CNNs "performed better than temporal models". [PAPER 6.2]
  - Their best single 3D model (I3D) scored 0.341 public; the ensemble scored 0.253. A 4-3D plus one 2D ensemble would be "almost as efficacious".
- What did not work (README, all quoted from the authors):
  - Training on losslessly saved PNG faces instead of MP4 faces (500 GB, about a week): the 3D CNNs overfit earlier. Local CV was better but LB was worse. They suspect the model learns individual actors' faces rather than general artefacts.
  - Cutting the maximum frames to 64, or stopping when a face moved more than one face diameter: worse LB.
  - A segmentation network on real-minus-fake difference masks: public LB about 0.5.
  - Skipping alternate frames as test-time augmentation: no help.
  - A fused 3D/2D model with learned ensemble weights: worse than 50:50 pooling.
  - Pooling across faces with something more complex than the mean.
  - SlowFast: easy to train but "overfitted profoundly, akin to a 2D CNN". MiCT: could not be fitted.
- Their validation loss was around 0.15, "less good" than many forum posts, but the LB was better. They stopped chasing local CV because it "correlated poorly with the LB". [PDF]

### 2.6 Top public-leaderboard team

- I could not identify the top public-leaderboard team from the sources I opened. **UNVERIFIED**.
- The Register says "All Faces Are Real" "had been first on the public Kaggle leaderboard in April". Synced calls it the top team on the "preliminary" leaderboard. These two sources differ on whether the lead was public or private. I could not settle it.
- The paper says public and private scores correlated, with many random submissions. [PAPER 6.1]

## 3. Cross-cutting lessons

### What all five had in common

- Pretrained backbones fine-tuned on DFDC only. EfficientNet-B7 (Noisy Student) in first and third place; EfficientNet-B3, Xception and WS-DAN in second; small EfficientNets, Xception, ResNet-34 and SlowFast in fourth; 3D CNNs (I3D, R2+1D and others) plus SE-ResNeXt50 in fifth. [Sections 2.1 to 2.5; META says most used B7, which I did not check across all teams]
- None used digital forensics features. [META]
- Face tracking or detection, aligned or tight crops, then a per-face or per-track score.
- Strong augmentation to fight overfitting, always some form of region removal or blending:
  - Seferbekov: landmark-based eye/nose/mouth blackout, GridMask-style dropout, SSIM-mask dropout.
  - NtechLab: Random Erasing plus real/fake mixup.
  - \WM/: WS-DAN attention dropping and attention cropping.
  - The Medics: 3D CutMix.
  - Meta summarises this as "face-region dropping and augmentation, including mixup-style blending". [META]
- Heavy use of the original/fake pairing: reuse of the real video's face boxes for the fakes (Seferbekov, Medics), and real/fake mixup (NtechLab), and difference masks (Seferbekov, Medics tried a segmentation head).
- Ensembles, and tuning aggregation toward the log-loss metric (confidence sharpening, hard-thresholded means).
- Nobody reports having much trust in local validation. WM says more training improved CV but not the leaderboard. The Medics say their CV and LB "correlated poorly".

### Where they differed

- 2D frame-by-frame versus 3D: Seferbekov, WM and NtechLab (mostly) are 2D. The Medics are mostly 3D. RobustForensics mix both. Temporal gains were small or mixed: NtechLab's 3D-conv model was "slightly better" than its 2D twin, the Medics found 3D CNNs better than RNNs, WM abandoned an LSTM, and Seferbekov said complex approaches did not help.
- Resolution: 380 (Seferbekov), 224x192 (NtechLab), 299/300 (WM), 256/299 (RF), 224 and 112 (Medics 3D). Higher resolution was not obviously better.
- Aggregation: confident-mean (Seferbekov), sharpen-and-confidence-weight with clip (NtechLab), plain mean (WM, Medics), thresholded max/min/mean rules (RF).
- Clipping: only NtechLab clearly clipped probabilities (0.01 to 0.99) and RF used a mild squeeze. Seferbekov used label smoothing 0.01 during training.
- Ensemble size: 1 model family times 7 seeds (Seferbekov), 3 models (WM, NtechLab), 8 (Medics), 11 (RF).

### Public versus private generalisation gap

Measured facts:

- Winners 2 to 5 were 37th, 6th, 10th and 17th on the public board. The winner was 4th. [META]
- On the private set, the best models scored a DFDC-only log loss of 0.17 to 0.22 but a real-videos-only log loss of 0.66 to 0.70. Chance (constant 0.5) is ln 2, about 0.693. [PAPER Table 2; MY CALCULATION for ln 2]
  Example: Seferbekov DFDC 0.1983 and Real 0.6605; averaging the two gives 0.4294, close to his overall 0.4279. [MY CALCULATION from Table 2]
  So the overall private log loss is about the mean of an in-distribution score and a near-chance score on organic videos.
- Best average precision on real videos only was 0.753 and ROC-AUC 0.734. [PAPER 6.2]
- Winner's accuracy on the black-box (private) set was 65.18%; best public-board accuracy was 82.56%. [META]

Reasons given by the sources:

- The private set was half organic internet videos, which none of the models had seen. [PAPER 3.5]
- New augmentations appeared in the private set (dog filter, flower crown, grayscale). [PAPER 3.6]
- The paper says the best models' DFDC-only performance was "very good" because the training set came from the same distribution. [PAPER 6.2]
- The Medics suggest, from their experiments, that PNG-trained 3D models overfit to actor faces. This is their opinion from one experiment, not a general result.

My reading (**HYPOTHESIS**): the leaderboard rewarded generalisation to unseen real videos (false-positive control), and public-set tuning on DFDC-style fakes did not transfer. I have no ablation that isolates this.

### What the paper says about real-world generalisation

- The abstract says a detector trained only on DFDC can generalise to real "in-the-wild" deepfake videos. [arXiv abs page]
- The evidence in the paper is that best models reach AP 0.753 and ROC-AUC 0.734 on the real (non-DFDC) half of the private set, and that DFDC-only scores correlate with real-video scores. [PAPER 6.2 and Figure 6]
- Meta's own post is more cautious: 65.18% accuracy for the winner and none above 70%. [META]
  Neowin's headline for the same results says "winner hits 65 accuracy" (title only, not opened).
- The paper also notes that in realistic conditions fakes may be less than one in a million videos, so even very accurate detectors will produce more false positives than true positives. It proposes a weighted precision/recall metric with alpha = 100 for this. [PAPER section 4 and Figure 9]
- Taken together: the 65.18% figure is verified (Meta blog). The paper's "generalises" claim rests on average precision of about 0.75 on a balanced set.

## 4. Repositories, licences and weights

Licences read from the GitHub API on 2026-11-21 (`gh api repos/<repo>`).
A repository licence covers the repo code only. Third-party pretrained weights and detectors have their own licences, which I did not check (**UNVERIFIED**).

| Repo | Team | Licence | Archived | Pretrained DFDC weights downloadable? |
|---|---|---|---|---|
| https://github.com/selimsef/dfdc_deepfake_challenge | Seferbekov (1st) | MIT | no | Yes: GitHub release `0.0.1`, 7 assets, 1.87 GB total (`download_weights.sh`). I confirmed the first asset answers HTTP 200 (266.9 MB). |
| https://github.com/cuihaoleo/kaggle-dfdc | \WM/ (2nd) | MIT | yes | Yes, per README: Google Drive folder (RetinaFace, `ckpt_x.pth`, `ckpt_e.pth`, `xception-hg-2.pth`). I did not test the Drive link. |
| https://github.com/NTech-Lab/deepfake-detection-challenge | NtechLab (3rd) | Apache-2.0 | no | Yes, per README: one Google Drive file, FP16 weights. Not tested. |
| https://github.com/Siyu-C/RobustForensics | Eighteen years old (4th) | MIT | no | Yes, per `inference/submit_models/README.md`: Google Drive folder. Not tested. Pretrained init weights listed in `pretrain/README.md`. |
| https://github.com/jphdotam/DFDC | The Medics (5th) | MIT | no | Not stated in the README. The repo has 0 releases. **UNVERIFIED**. The README points to the Kaggle notebook linked above, which attaches the weights as datasets. |

Dataset licence: the Meta dataset page does not state a licence. It asks users to cite the paper and requires an AWS account with an IAM user and access keys. [Meta dataset page]
Kaggle competition rules (permitted use after the competition): I could not read the rules page. **UNVERIFIED**. The old data page copy only says to "accept the competition rules" and "read the rules fully because they cover permitted use". [GIST]

## 5. Notable public Kaggle notebooks

Listed by votes (from `kaggle kernels list --competition deepfake-detection-challenge --sort-by voteCount`).
Base URL: https://www.kaggle.com/code/<ref>.
I read the content of two notebooks (marked "read"). For the others, the one-line description comes only from the title and author, so treat it as **UNVERIFIED** beyond that.

| Notebook | Votes | Line |
|---|---|---|
| gpreda/deepfake-starter-kit | 2229 | "DeepFake Starter Kit" by Gabriel Preda. Starter and EDA. |
| robikscube/kaggle-deepfake-detection-introduction | 1297 | Rob Mulla's introduction to the data. |
| timesler/facial-recognition-model-in-pytorch | 1105 | Face model in PyTorch (facenet-pytorch). |
| humananalog/inference-demo | 987 | "Inference Demo": a reference inference notebook. |
| timesler/guide-to-mtcnn-in-facenet-pytorch | 808 | Guide to MTCNN in facenet-pytorch, the detector Seferbekov and the Medics used. |
| timesler/fast-mtcnn-detector-55-fps-at-full-resolution | 342 | Faster MTCNN usage. |
| timesler/comparison-of-face-detection-packages | 337 | Compares face detectors. |
| humananalog/binary-image-classifier-training-demo | 336 | Training demo for a frame classifier. |
| vaillant/dfdc-3d-2d-inc-cutmix-with-3d-model-fix | 363 | Ian Pan's account. The Medics' own inference notebook (3D plus 2D with CutMix), linked from their README. |
| zaharch/data-leak-in-metadata | 311 | read. Shows that the `display_aspect_ratio` field in video metadata predicted the label in the sample data (missing means real, 16:9 means fake), and in the public test set with some exceptions. A good example of a leak a tutorial should warn about. |
| robikscube/faceforensics-baseline-dlib-no-internet | 643 | FaceForensics++ baseline with dlib, offline. |
| hmendonca/proper-clustering-with-facenet-embeddings-eda | 302 | Clustering faces with FaceNet embeddings; relevant to identity leakage between train and validation. Title only. |
| unkownhihi/dfdc-lrcn-inference | 462 | Inference for an LRCN (CNN plus LSTM). |
| khoongweihao/xception-resnext-ensemble-inference | 373 | An Xception plus ResNeXt ensemble. |
| greatgamedota/xception-classifier-w-ffhq-training-lb-537 | 227 | Xception trained with FFHQ real faces as extra data (score in the title: LB 0.537). |

In the leak notebook I confirmed the claim from its text.
Its author says the thresholds for the exceptions were chosen with a solver on "available submissions", so it is also a lesson about public-leaderboard probing.

## 6. Current access status of the data (checked 2026-11-21)

Checked with the `kaggle` CLI under the account on this machine, which has accepted the competition rules.
Whether a new account without accepted rules sees the same: **UNVERIFIED**.

- `kaggle competitions files deepfake-detection-challenge` lists 802 files, 4.4 GB total:
  - `sample_submission.csv` (6,815 bytes).
  - `test_videos/`: 400 mp4 files, 2.57 GB.
  - `train_sample_videos/`: 400 mp4 files plus `metadata.json`, 1.87 GB.
- A download of `train_sample_videos/metadata.json` (29.6 kB) succeeded. It has 323 FAKE and 77 REAL entries.
- The full training set is not in the Kaggle file list.
  A third-party copy of the old data page says: 50 parts, each "about 10 GB", full set "just over 470 GB", served from a GCS bucket after accepting the rules. [GIST]
  I could not verify those sizes or that the bucket still works. Per-part sizes: **UNVERIFIED**.
  Seferbekov's and NtechLab's training scripts expect folders named `dfdc_train_part_0` to `dfdc_train_part_49`, which matches 50 parts. [SEL; NTECH]
- Meta's dataset page (ai.meta.com/datasets/dfdc) offers a preview dataset (5k videos, two modification methods) and the full dataset (124k videos, eight methods). Access needs an AWS account with an IAM user and access keys. It states no licence. [Meta dataset page]
  Why it says 124k rather than the paper's 128,154: **UNVERIFIED**.
- The final test set (the DFDC-like half of the private set, about 5,000 videos by my arithmetic from the paper) was released by Meta. Where it is hosted now: **UNVERIFIED**.
- A Hugging Face mirror of some DFDC data exists (a single 8.15 GB `DFDC.zip` in one listing). I did not check its licence or completeness.
- Terms: the Kaggle rules page was not readable by my tools. **UNVERIFIED**. The dataset page asks users to cite the paper.

## Sources opened

- arXiv 2006.07397v4 PDF (read as text): https://arxiv.org/pdf/2006.07397 (abstract page https://arxiv.org/abs/2006.07397).
- Meta AI results post: https://ai.meta.com/blog/deepfake-detection-challenge-results-an-open-initiative-to-advance-ai/
- Meta dataset page: https://ai.meta.com/datasets/dfdc/
- The Register: https://www.theregister.com/2020/06/18/facebook_deepfake_kaggle_contest/
- Synced: https://syncedreview.com/2020/06/14/facebook-and-kaggle-face-backlash-after-disqualifying-apparent-deepfake-detection-challenge-winner/
- fast.ai forum thread: https://forums.fast.ai/t/kaggle-dfdc-failure/73211 (shows only the author's claim).
- Habr article: https://habr.com/ru/articles/506746 (secondary, Russian).
- Gist copy of the Kaggle data page ("GIST"): https://gist.github.com/1dbb96d830b99fd56f464e4b56c7c6dd
- GitHub repositories listed in section 4 (READMEs, code, release listings, model summary PDFs for WM and The Medics).
- Kaggle CLI (competition list, leaderboard, file list, kernels list, one metadata download, one notebook pull).
- Opened but empty or unusable: https://www.kaggle.com/c/deepfake-detection-challenge/data and /rules (page text did not render), https://dfdc.ai (title only), EURECOM PDF (binary only).
- Not opened: Kaggle discussion write-up posts of the winners (no URL found), Neowin article (title seen in search only).
