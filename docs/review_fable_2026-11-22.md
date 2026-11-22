# Review of the notebooks of 2026-11-21/22

Reviewer: Fable, read-only, 2026-11-22 08:35-09:05 CET, on the Mac.
Scope: attacks 06-10, voice 05-06, images 03, wild 01, plus `attacks/README.md`, `voice/README.md`, `images/README.md`, `wild/README.md` and `docs/overview.md`.
The task said ten notebooks and listed nine; `attacks/05_fgsm_linear` was not in the list and I did not review it.
Method: I read each `.py` source whole and every printed output of the executed `.ipynb`.
I ran no notebook and no model.
I ran three light checks, named where they are used.
Line numbers refer to the `.py` under `*/notebooks/src/`.

Counts: 3 high, 9 medium, 9 low.

## High

### H1. attacks 08: the two clips that "resist" were probably never attacked (HYPOTHESIS, mechanism measured on a toy, full pipeline not run)

Claim: `08_bpda_physics.py:259`, "Two clips resist at every budget: 2 of 12 stay flagged from ε = 4 to ε = 32".
`attacks/README.md:71` goes further: "The same 2 of 12 stay flagged up to ε = 32".
Evidence 1: the stand-in check table prints `acc_cv` stand-in = `nan` for exactly two clips, 928553e269 and 36288be7af.
Both are flagged clean (P(fake) 0.412 and 0.436, threshold 0.386).
Evidence 2: line 154 takes `flow[t][m[t]].mean(0)` with no guard, so a frame with an empty mask gives NaN.
The true pipeline drops such frames (`src/pvd/physics.py:184-186`); the stand-in does not.
Evidence 3: line 170 replaces the NaN feature with `torch.where`, which fixes the forward value but not the gradient.
Toy check (CPU, 5 frames, one empty mask, same formulas): `acc_cv` = nan and only 20% of the gradient entries are finite.
The same check shows `torch.sign(nan)` = 0, so line 203 takes a zero step wherever the gradient is NaN.
NaN at the RAFT output spreads to all input pixels of the frame pair, so these two clips most likely stay at `x0` at every ε.
That predicts exactly 2 of 12 flagged at all four budgets, which is what the table shows (0.167 four times).
I have not confirmed this on the real pipeline; the per-clip rows of `res` would settle it in one line.
Consequence: lesson 3 reports a stand-in bug as robustness, and the true result may be 0 of 12.
The README's "the same 2" is not measured; the notebook itself says "I have not checked which two clips they are".
Fix: in `stand_in_features` keep only frames with `m[t].any()` before building `vt`, as `trajectory_stats` does.
Add `assert torch.isfinite(g).all()` in `bpda`.
Print the per-clip clean and attacked scores, and rerun.

### H2. images 03: the control does not control what lessons 2 and 5 claim, and Wang's "blind" is confounded by the resize

Claim: `03_synthbuster.py:197`, "The probe learned 'fake vs ImageNet photo', and anything that is not an ImageNet photo looks fake to it".
Claim: line 200, "here it uses a content property of the reals".
Evidence: the control set is one frame from each of 433 real videos, cut by ffmpeg (line 173).
Those frames differ from ImageNet photos in content and also in codec (H.264 or AV1), chroma subsampling, motion blur and scaling.
The control shows that the 5% threshold does not carry over to video frames (63.5% flagged, n = 433 from four sources).
It does not show which property the probe uses, and it tests no real still photo outside ImageNet.
The table column is even named "real photos".
So "content property" and "anything that is not an ImageNet photo" are unmeasured and not labelled HYPOTHESIS.
The same sentence is in `images/README.md:56` and `docs/overview.md:43` ("it learned 'not an ImageNet photo'").
Fix: label the cause HYPOTHESIS, and add a control of real still photos that are not ImageNet (the Unbiased GenImage reals are ImageNet too, so they do not serve; RAISE or any camera JPEG set does).

Claim: line 198, "calibrated, but blind ... A ProGAN-trained CNN does not see 2023 diffusion images".
Evidence: Wang's network is scored on 1,024 px PNGs downscaled 4.6 times to 224 px and re-saved as JPEG q96.
That resize removes the high-frequency trace this detector reads; attacks 02 already found a resize confound for the same network.
The measured statement is "does not see them after a 4.6x downscale" (0.2-15% caught, SD 2 40.6%).
Fix: add one arm with a 224 px centre crop of the native PNG, no resize, and report both.

### H3. attacks 06: lesson 2 contradicts the notebook's own tables

Claim: `06_ensemble_transfer.py:194`, "Stacking is the worst use of the budget".
Evidence, held-out accuracy: stacked is lower than or equal to best-single in all 12 cells (for example ε = 8: 0.636-0.808 against 0.687-0.869).
Evidence, white-box accuracy: stacked is lower than joint in 10 of 12 cells, equal in 1, higher in 1 (ε = 2, ConvNeXt held out: 0.114 against 0.327).
So stacking beats the single attack on transfer and beats the joint attack on the attacked models at ε = 2 and 4.
The lesson's supporting numbers (0.02-0.15 against 0.00-0.02) compare a mean over three models with one model on its own change, which is not the same quantity.
Line 10 also says of stacking "the budget doubles", while the code clips the sum to ±ε (cell 5).
Fix: replace lesson 2 with what the table shows: stacked sits between single and joint on the held-out model, and joint is the best transfer for the CNNs.
Delete "the budget doubles" or say "would double without the clip".

## Medium

### M1. attacks 10: the ε = 0.5 rows are not a 0.5 grey-level attack

Code: `10_sibling_checkpoint.py:21` sets `EPS = [0.5, 1, 2, 4]`; lines 106 and 118 round to whole grey levels.
Toy check on all 256 levels: `(x0 ± 0.5/255)` after `round()` changes 50-74% of the values by one full level and the rest by zero.
So the ε = 0.5 rows are a sparse ±1 attack whose pattern depends on float rounding, and the random ±0.5 control is the same kind of thing.
The Lessons do not quote the ε = 0.5 rows, so no lesson number is wrong; the table and the figure axis are.
Fix: drop 0.5 from `EPS`, or do not round and say the image is then not an 8-bit file.

### M2. attacks 10: "the attacker needs one of them" is an extrapolation from two checkpoints

Claim: line 142, "Averaging the two checkpoints is no defence ... The winner averaged seven siblings; the attacker needs one of them."
Evidence: the average tested contains the attacker's own checkpoint at weight 1/2 (90% of fakes at ε = 1).
With seven, the attacker's checkpoint has weight 1/7; the nearer measured number is the pure sibling transfer, 77% of 31 fakes.
`docs/overview.md:141` repeats "An ensemble of the same recipe is no defence".
Fix: label the seven-checkpoint sentence HYPOTHESIS and say the tested average includes the attacked model; or load more seeds and test an average that excludes seed 111.

### M3. overview and attacks 08: "made them look more fake to the other detector" is false for the cited attack on V-JEPA

Claim: `docs/overview.md:140`, "each of those two attacks left the other detector flagging the clips, and made them look *more* fake to it".
Claim: `08_bpda_physics.py:260`, "each attack ... makes the clip look more fake to the other one".
Evidence: the overview cites the 2-grey-level attack of attacks 07.
At ε = 2 the physics detector flags 5 of 8, down from 6 of 8, and its median P(fake) falls from 0.447 to 0.411.
Only ε = 8 raises it (8 of 8, median 0.518), and random ±2 noise raises it as much (median 0.516).
Fix: say "left the other detector flagging most clips"; keep "more fake" for 08 -> V-JEPA only, where it is measured (0.029 to 0.598).

### M4. attacks 09: the random control has 100 times fewer queries than the evolution

Claim: `09_one_pixel.py:250`, "The search matters, not only the budget ... the evolution roughly doubles the rate".
Evidence: the control draws 400 random candidates (line 200); the evolution evaluates up to 400 x 101 = 40,400.
The best of 400 random candidates is the evolution's own generation 0.
So the table separates "generation 0" from "generations 1-100", not "search" from "more random tries".
Fix: give the control 40,400 random candidates, or report the success rate at `generations == 0` and at 100 from `res`.

### M5. voice 05: "at or below chance" does not hold for the silence detector, and "more often wrong than right" is inside the CI

Claim: `05_in_the_wild.py:157`, "Benchmark-trained detectors are at or below chance in the wild".
Evidence: silence + duration on In-the-Wild has AUC 0.579, CI [0.525, 0.626], EER 0.439: above chance.
LFCC raw has AUC 0.397 with CI [0.273, 0.552], which includes 0.5; LFCC trimmed 0.483 [0.346, 0.642].
So one detector is above chance and two cannot be told from chance; none is shown to be reversed.
This also sits oddly beside the title of lesson 1: each silence number alone reverses (AUC 0.353), the fitted silence detector does not.
`docs/overview.md:54` says "fall to chance or worse".
Fix: "fall to chance (LFCC) or near it (silence, AUC 0.58)", and drop "more often wrong than right".
Line 156, "The benchmark's silence came from how its real speech was recorded", is an inference from two datasets; label it HYPOTHESIS.

### M6. attacks 08: "a larger budget lowers the median" quotes two of four points

Claim: line 259, "A larger budget lowers the median (0.095 at ε = 4, 0.060 at ε = 32)".
Evidence: the medians are 0.095, 0.168, 0.125, 0.060 at ε = 4, 8, 16, 32.
ε = 8 and 16 are worse than ε = 4.
Fix: quote all four and say the trend is not monotone on 12 clips.

### M7. voice 06: "silence carries no information" disagrees with the notebook's own table

Claim: `06_wavefake.py:145` "the silence shortcut is gone"; `voice/README.md:130` "Silence carries no information"; `docs/overview.md:55` "no information at all".
Evidence: trailing silence alone has AUC 0.609-0.636 for six vocoders and 0.377 for HiFi-GAN.
The silence detector trained on WaveFake reaches EER 0.395-0.422 (lesson 5 says so).
What is at chance is leading silence (AUC 0.501-0.538) and the ASVspoof-trained silence detector (EER 0.497-0.503).
Fix: "leading silence carries no information; trailing silence a little (AUC about 0.62)".

### M8. wild 01: one flag in five windows, and two claims with no cell behind them

Claim: `01_haggis.py:155`, "The last window is flagged"; `wild/README.md` and `README.md:159` say "the evidence leans AI".
Evidence: five windows are each tested at a 10% false-alarm rate (line 126).
ESTIMATE: a real reel gets at least one flag with probability 1 - 0.9^5 = 41% if windows were independent.
Probe A does not flag the window (87th percentile), and nothing is flagged at 1%.
The notebook's own lesson 4 says "nothing here is conclusive", so "leans AI" in the two READMEs is stronger than the notebook.
Claim: line 156, the label reads "JAEN BAERY" in every frame from 16.6 to 19.8 s "at full resolution".
Evidence: the only label cell shows six crops at 16-21 s scaled to 200 px wide; no full-resolution cell exists.
Fix: add the 41% ESTIMATE to lesson 2, change the READMEs to "one window flagged at 10%, not conclusive", and add the full-resolution crop cell or mark the label reading as seen outside the notebook.

### M9. attacks 07: an unlabelled explanation, and "12 statistics" where the probe has 19

Claim: `07_attack_world_model.py:202`, "noise that fools V-JEPA adds high-frequency motion the flow statistics read as unnatural".
Evidence: nothing in the notebook measures this, and random ±2 noise moves the physics median as far (0.516) as the ε = 8 attack (0.518).
Fix: label it HYPOTHESIS and mention the random-noise row.
The same line says "12 hand-made statistics"; cells 2 and 6 and `FT.PHYSICS_FEATURES` say 19 (12 is the number rewritten in attacks 08).

## Low

L1. `06_ensemble_transfer.py:7`: "a change computed on one model transfers poorly" misstates Liu et al.
Their abstract says non-targeted examples transfer easily and targeted ones almost never do; ensembles are their fix for the targeted case.
L2. `08_bpda_physics.py:9`: "broke 7 of the 9 defences ... that relied on a missing gradient".
Athalye et al.: 7 of 9 ICLR 2018 defences relied on obfuscated gradients; 6 were circumvented completely and 1 partially.
L3. `06_ensemble_transfer.py:197`: the heading "0 of 99 everywhere" and the same line's "one photo in one setting: 0.01" disagree; it is 1 of 99 in one of 16 settings.
Line 198 "half the held-out CNN's answers flip" is 41-50%.
L4. `06_wavefake.py:75`: "the CI is over sentences", but section 2 computes no CI.
Line 147: four of the seven vocoders are MelGAN variants, so a held-out MelGAN has siblings in training; WaveGlow (0.048) is the fairer "unseen" case.
L5. `03_synthbuster.py:2`: "nine newer generators"; GLIDE and SD 1.3/1.4 are of the same age and family as the GenImage training generators (GLIDE, SD 1.5, Wukong).
L6. `10_sibling_checkpoint.py:4` says seven checkpoints with different seeds; `src/pvd/dfdc.py:228` says "7 checkpoints (5 seeds)".
`attacks/README.md:89` still lists seed 111 only.
L7. `09_one_pixel.py:154`: after the last generation the function returns `ok[argmin f]`, not `ok.any()`, so a success in the last generation can be missed (a small undercount, not measured).
The 12 B7 crops come from at most 6 videos, and the B7 search is 1,260 evaluations against 40,400 on CIFAR; lesson 4 says so, the title's "why it fails" does not.
L8. attacks 07 and 08: both thresholds are the 90th percentile of 22 real takes from the test scenes (`07:76`).
The V-JEPA probe scores the clean fakes at 0.01-0.07, so "flags 8 of 8" holds only at that fitted threshold of 0.002; the numbers are printed, the caveat is not.
L9. `07_attack_world_model.py:114`: PGD changes frames 0-11 only (V-JEPA reads 12), the random control changes all 14, and physics reads all 14.

## Checked and found correct

Every number in every Lessons cell matches the printed output, except the items above (H3, M6, M9, L3).
Every number for these notebooks in the three READMEs and in `docs/overview.md` matches the notebooks, except M3, M7, M8 and the "same 2" of H1.
images 03: the reused cache `tiny_equal_500.npy` has 7,000 rows and the sample line is identical to images 01 line 190, so labels and features are aligned.
images 03: 0 of 2,000 held-out real file names occur among the training reals (17,500 unique names; listed on disk today).
wild 01: the manifest has 637 clips and the extra manifest 98 Sora and Kling clips, as the text says.
voice 05: the in-domain split is by speaker and the scaler is inside the pipeline; no leak found.
voice 06: the split is by sentence and the test reals are half B only; the single-reader limit is stated as a HYPOTHESIS.
attacks 06, 07, 10: PGD sign, projection, clamp order and final rounding are correct for whole-level ε.
attacks 07: the torch preprocessing check and the recomputed-physics check are real controls and pass (to 0.001).
`docs/overview.md:139` "hid 7 of the 9" is a valid deduction, because BPDA never returns a clip scored higher than clean.

## Clean notebooks

No notebook is free of findings.
Closest to clean: voice 06 (wording only, M7 and L4) and attacks 07 (M9, L8, L9).
Numbers fully consistent, findings about interpretation only: voice 05, attacks 09, attacks 10, wild 01.
Need a rerun or a new arm before the headline stands: attacks 08 (H1), images 03 (H2).
Needs a text fix only: attacks 06 (H3).

## Not checked

I did not rerun any notebook, so H1 is a HYPOTHESIS until the per-clip rows are printed.
I did not check the run times quoted in the Lessons cells.
I did not open the figures.
I did not verify the Synthbuster, WaveFake or In-the-Wild paper details beyond what is flagged in L1 and L2.
