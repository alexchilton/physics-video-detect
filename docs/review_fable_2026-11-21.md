# Review of physics-video-detect, 2026-11-21

Reviewer: Fable (independent read; the README conclusions were not assumed).
Scope read in full: `README.md`, `docs/ideas.md`, `src/pvd/*.py`, `tests/test_physics.py`, `scratch/nb_src/00..05`, `scripts/`, and the text outputs of the executed notebooks 00-04.
`docs/papers.md` was skimmed by heading only.
Nothing was run on the GPU and no model was fitted.
All numbers marked VERIFIED come from a command on the cached tables (`data/manifest.csv`, `data/cache/features/flow_common_raft_mask.csv`, `outputs/02/surprise_common_vitg_c8_h4_s2_f1.csv`) or from a notebook output cell, on the Mac, 2026-11-21.
Everything marked SUSPECTED is unmeasured.
I did not look at the figures or GIFs, and I did not check the citations in `docs/papers.md`.

## 1. Overall verdict

The repo is an honest, well-organised exploration, and its main negative result (physics and surprise do not work training-free on this data) is believable.
The positive results are weaker than the README says, for three reasons.
First, the "95% cluster-bootstrap CIs" are, by construction, the minimum and maximum of the three per-generator AUCs; they are not confidence intervals.
Second, real and fake still differ in ways the nuisance set does not hold (frame interval, aspect ratio, real source identity), and two headline "physics" findings (arrow of time, acceleration regularity) come from the Physics-IQ lab source alone.
Third, the topic labels do not select physical events: the real "crash" clips end before the crash, and most "crash" fakes show wreckage or news screens.
The dataset cannot yet answer the project question; the matched image-to-video experiment can, and it can be run with an open model.

## 2. Strengths

- The negative results are reported plainly: fakes are less surprising, toy fakes barely move the score, combining does not help, the mask is poor (IoU 0.05).
- Nuisance baselines sit beside every result, and a real-vs-real source control exists (notebook 01, C6b).
- The surprise code encodes the context alone, and the notebook checks this against the leaky path and two trivial predictors (02 cell 7: predictor 0.489, leaky 0.501, zeros 0.571, copy-last 0.601).
- The sign of raw surprise is the same against all four real sources (VERIFIED: fake-vs-source AUC of `jepa_max` is 0.25 Vript, 0.34 Physics-IQ, 0.31 Nexar, 0.22 UCF-Crime), so "fakes are less surprising" is not a single-source effect and is not only resolution.
- Data hygiene is good: byte-identical Physics-IQ takes are dropped, groups keep scenes and YouTube videos together, integer-only fps decimation is argued and implemented, licences are stated.
- Grad-CAM carries a randomisation check and the heatmaps carry a "prediction error, not manipulation" label.
- The physics functions are tested on analytic fields with known answers (16 tests pass; `.venv/bin/python -m pytest -q`, 8.4 s).
- Teaching structure is right: toy field first, toy simulator second, real data third; every notebook opens with the question.
- The folds really are leave-one-generator-out (03 cell 8 prints svd, cogvideo, modelscope as the three test folds).

## 3. Problems, ranked by severity

### P1. The "95% CI" is the range of three numbers (VERIFIED)

Evidence: `src/pvd/stats.py:29-34` resamples groups; every fake group is a whole generator (`src/pvd/data.py:172`), so the fake side has 3 clusters.
A resample draws the same generator three times with probability 3/27 = 11%, 3.7% per generator.
3.7% is more than 2.5%, so the 2.5th and 97.5th percentiles land on "worst generator only" and "best generator only".
Check: `ST.bootstrap_ci(ST.auc, y, jepa_max, group, 2000)` gives 0.286 [0.149, 0.497]; the per-generator AUCs are 0.151, 0.199 and 0.509.
The same holds in notebook 03: physics + surprise CI [0.585, 0.787] against per-generator 0.578, 0.684, 0.787; nuisance CI [0.592, 0.915] against 0.579, 0.795, 0.920.
The clip-level CI for the same score is [0.24, 0.33].
Why it matters: the README tells the reader to "read the CIs, not the point values" (`README.md:151`), but the brackets carry no sampling information beyond "three generators differ".
The bootstrap also holds the fitted model fixed, so it has no training variance in it.
No interval from three clusters can support a statement about unseen generators in general.

### P2. Leave-one-generator-out is not leave-one-source-out (VERIFIED design, SUSPECTED size)

Evidence: `scratch/nb_src/03_combine_and_compare.py:87-100` and `04_baseline_gradcam.py:144-151` split 248 real groups at random over three folds.
Every training fold therefore holds lab, dashcam, CCTV and web reals from the same four sources as the test fold.
A probe only has to recognise "Physics-IQ table, dashcam, CCTV, YouTube" to do well on a generator it never saw.
180 of 433 real clips are Physics-IQ, a single lab setup that no fake resembles.
Why it matters: the headline "V-JEPA 2 pooled tokens 0.891" (`README.md:161`) and "learned detectors catch these generators" (`README.md:155`) may measure source recognition.
I did not measure how much; the test is cheap (section 4, item 1).

### P3. Format confounds outside the nuisance set (VERIFIED)

Evidence: `src/pvd/features.py:46` lists five nuisance features: sharpness, native short side, brightness, contrast, high-frequency fraction.
Single format variables not in that list, AUC real vs fake on the 625 clips: native fps 0.000 (every fake is at 10 fps or less, every real at 16 or more), native duration 0.020, effective frame rate in the common view 0.861 (1.000 against Vript alone), aspect ratio 0.331.
The common view is not at one frame rate: `features.py:65-69` gives 10.0 fps for SVD, 8.0 for CogVideo, ModelScope and Physics-IQ, 7.5 for UCF and Nexar, and 6.0 to 8.0 for Vript.
Every per-frame motion feature (`vacc_med`, `jump_rel`, `accel_rel`, `acc_cv`) and the surprise horizon (4 frames = 0.40 s for SVD, up to 0.67 s for some Vript clips) scale with that interval.
Spearman correlation of `jepa_max` with effective fps is -0.37 over all clips, -0.23 within reals, -0.22 within fakes.
V-JEPA sees a centre square (`src/pvd/jepa_surprise.py:73-79`): about 88% of the width of a square fake and about 49% of a 16:9 real.
Why it matters: "nuisance only 0.765" is a lower bound on what format can do, not the bar the README treats it as.
HYPOTHESIS: part of "fakes are less surprising" is "SVD has a shorter time step and CogVideo barely moves" (median flow 0.80 px/frame for CogVideo against 3.5 for ModelScope, which sits at chance).

### P4. The arrow-of-time result is a Physics-IQ result (VERIFIED)

Evidence: median `jepa_ratio_reversed` by source in the common view: Physics-IQ 0.983, Vript 1.007, Nexar 1.003, UCF 1.004; fakes 1.002 (CogVideo), 1.007 (ModelScope), 1.001 (SVD).
Fake-vs-source AUC of the ratio: 0.774 against Physics-IQ, 0.432 against Vript, 0.528 against Nexar, 0.466 against UCF.
The pooled AUC 0.587 in `README.md:196` is therefore the lab source against everything else, real web video included.
The 83-100% figure comes from 18 Physics-IQ clips (`02_vjepa_surprise.py:325-326`, `head(6)` over three topics), reused for all five settings; 0.944 is 17 of 18.
The README does not give that n.
Why it matters: real web video shows no arrow of time by this measure, so the measure cannot separate real web video from generated video.

### P5. "Acceleration regularity" is also mostly Physics-IQ (VERIFIED)

Evidence: median `acc_cv` by source: Physics-IQ 0.915, Vript 0.760, UCF 0.729, Nexar 0.620; fakes 0.612 to 0.661.
Fake-vs-source AUC: 0.267 against Physics-IQ, 0.382 Vript, 0.394 UCF, 0.514 Nexar.
Physics-IQ clips move 0.6 px per frame in the common view, so the "acceleration" there is close to flow noise, and noise has a high coefficient of variation.
The take-1/take-2 table agrees: `acc_cv` has the second-worst signal-to-noise ratio of all features (1.55; 01 cell 45).
Why it matters: `README.md:197` presents this as the physics finding.

### P6. Topics do not select physical events (VERIFIED)

Evidence, real side: Nexar clips start 3.5 s before the event (`data.py:211`), and the common view keeps the first 14 frames at 7.5 fps = 1.87 s (`features.py:65-68`, `n_used` = 14 for every clip).
So no Nexar "crash" clip contains its crash; the view ends about 1.6 s before it.
UCF clips start 1.5 s before the annotated start (`data.py:232`), so they hold about 0.4 s of the event.
Evidence, fake side: of the 24 crash fakes, about half are aftermath or screens ("a wrecked car on the side of the road", "a news anchor standing next to a crashed car", "a screen shot of a news article about a plane crash").
Falling-rigid fakes include "a poster of a soccer player with his foot on the ball" and "a close up of a sign that says run and roll".
`water\w*` in `src/pvd/config.py:52` matches "watermelon": `topic_of("a watermelon sitting on top of a table")` returns liquid.
Why it matters: "crash is the one topic where format fails and surprise does not" (`README.md:190`) compares dashcam driving with pictures of wrecks.
The per-topic table cannot be read as physics per topic.

### P7. Model choice was made on the test folds, and pooled out-of-fold AUC mixes three models (VERIFIED)

Evidence: flow physics is 0.619 with logistic regression and 0.726 with gradient boosting (03 cell 8); `README.md:168` reports only 0.726.
Surprise and nuisance are reported with logistic regression, where that is the better of the two (nuisance gradient boosting is 0.676 [0.17, 1.00]).
The per-topic table (`README.md:180-188`) uses logistic regression for flow physics, so its column belongs to the 0.619 model, not the 0.726 one.
`03_combine_and_compare.py:94-107` pools scores from three differently trained models into one AUC.
The per-generator AUC (`:184-190`) ranks one generator's fakes, scored by the model that never saw it, against all reals, two thirds of which were scored by models trained on that generator.
Why it matters: differences of 0.01 to 0.05 between rows are inside this noise; the direction of the pooling bias is unknown (not measured).

### P8. Tests check the maths, not the pipeline (VERIFIED)

Evidence: `tests/test_physics.py:131-143` checks gravity and jumps on the simulator's TRUE flow with a perfect mask.
On RAFT flow with the heuristic mask, notebook 01 cell 16 gives `vacc_med` 0.060 for the real toy ball (truth 0.35) and `jump_rel` 63.5 for the pass-through ball.
The test asserts pass-through is below 0.2 times the real value; in the pipeline it is 25 times above it.
The feature table in notebook 01 says "collisions without impulse (too little)"; the pipeline shows the opposite and the notebook does not comment.
No test covers `data.py` (`decimated_fps`, `match_generated`, the event windows), `topic_of`, `features.view_frames`, `masks.motion_mask`, `jepa_surprise` (token order, controls), `embed.restrav`, or the three-cluster bootstrap case.
The bootstrap test (`:113-122`) uses 20 groups, so it cannot see P1.
Why it matters: the bugs that would change a result table are in the untested half.

### P9. Reproducibility gaps (VERIFIED)

- `scratch/` is gitignored (`.gitignore:3`), so `scratch/nb_src/*.py` and `scratch/build_notebooks.py`, the sources of the "GENERATED" notebooks, are not in the repo (`git ls-files` shows none of them).
- `build_notebooks.py` still names `notebooks/src/` and `scripts/build_notebooks.py` in its docstring.
- The executed notebook 03 differs from its source in cell 15 (per-topic CIs were added to the source after the run).
- `src/pvd/embed.py` is untracked and `src/pvd/data.py` is modified; notebook 05 depends on both.
- Caches are keyed by clip id, view name and config tag only (`features.py:75,98`, `jepa_surprise.py:214`); a change to `physics.py`, to the mask, or to the definition of the common view silently reuses old numbers.
- No lock file; `pyproject.toml` has lower bounds only (installed: torch 2.15.0, transformers 5.23.0, scikit-learn 1.9.1).
- The Vript sample is "the first 10 GB of a stream"; it is reproducible only while the archive keeps its byte order.
- One seed for the GRU and transformer (`04_baseline_gradcam.py:209`), 60 epochs, no validation.
- `.git` is 230 MB after about 20 commits because 70 MB of executed notebooks are committed on each run.

### P10. Smaller points

- Surprise has a narrow range: all toy and real scores sit between 0.476 and 0.515, and predicting zeros scores 0.571; the real-vs-fake median gap is 0.0089 against a take-to-take noise of 0.0025 (02 cell 26). The sanity check uses one clip. fp16 on MPS is not checked against fp32 (SUSPECTED to matter at the third decimal).
- Upside-down clips are LESS surprising than the original in 72 to 94% of the 18 lab clips (02 cell 28). That is as systematic as the reversed result and is unexplained; it suggests the score reacts to image layout more than to gravity.
- The zero-shot Mahalanobis test fits one Gaussian to four very different real sources. Fakes sit between them (flow magnitude AUC is 0.24 against Vript and 0.75 against Physics-IQ), so a distance from the pooled mean cannot see them. "Zero-shot fails" is true for this reference set, not for the idea.
- The single-clip report prints a "90% interval over CV folds" (`src/pvd/report.py:39`, `03_combine_and_compare.py:272`) that is the 5th to 95th percentile of three numbers.
- `spec_slope` is fitted on k = 4 to 32 at 256 px (`physics.py:72`), but RAFT predicts flow on a 1/8 grid, so k above about 16 is set by its upsampler (SUSPECTED; not measured).
- `up_cos` and `up_frac` are "gas only" by their own docstring but enter the classifier for every topic (`features.py:43-45`).
- Notebook 05, blur matching: `data.blurmatch` (`data.py:391-401`) degrades the already normalised clip, so every blurred real carries a second H.264 pass that no fake has; a draw of 704 px on a 512 px clip does nothing but that. Notebook 05 also does not print or assert that `folds_m` holds one generator per fold.
- Stale text: `00_data.py:314` says crash has fewer real clips than fakes (now 74 real, 24 fake); `flow.py:77` mentions 384 px; `pyproject.toml` says "smoke/fluid video"; `download.py` defines `GVB_ARCHIVES` twice (lines 130 and 248); `jepa_surprise.py:159-160` has two docstrings; the README layout omits `embed` and `remotezip`.
- Notebooks 03 and 04 end with caveats written before the results; the reading of the actual numbers lives only in the README.

## 4. Improvements, ranked by value per effort

1. **Source-by-generator AUC matrix from the caches (CPU, minutes).** For each held-out generator and each real source, report the AUC of that generator's fakes against that source's held-out reals only, one model per fold. Add a leave-one-real-source-out arm (train on three real sources and two generators, test on the fourth source and the third generator). What must be true for the learned detectors to stand: the Vript-only and leave-source-out numbers stay near 0.8 to 0.9.
2. **Replace the brackets (minutes).** Print the three per-generator AUCs, each with a clip-level or scene-level CI for the real side, and say "three generators, no inference to others". Keep the cluster bootstrap for the real side only.
3. **Fix the README wording (minutes).** See section 5.
4. **Widen the nuisance set (CPU, minutes).** Add effective fps, aspect ratio and flow magnitude, rerun notebook 03, and report physics and surprise against that bar.
5. **Fix one model before looking (minutes).** Choose logistic regression or gradient boosting once and report it for every feature set.
6. **Audit the 192 fake captions by hand (one hour).** Keep clips that show an event in motion, fix `water\w*`, and report how many remain per topic.
7. **Event-centred windows (GPU, small).** Centre the common view on the annotated event for Nexar and UCF (74 clips), recompute flow and surprise, and redo the crash row.
8. **One time base (GPU, medium).** Recompute the common view so the frame interval is equal for all clips (for example 16-fps Physics-IQ against 8-fps fakes at step 2, and 30-fps sources resampled to exactly 8 fps with the judder cost stated), or stratify every result by effective fps.
9. **Matched image-to-video fakes without waiting for hand-made clips (GPU, medium).** SVD is open and takes a start frame; run it on the Physics-IQ switch frames on Kaggle or the 3080 and fill `data/generated_matched/`. This removes content, camera, resolution and frame-rate confounds at once and gives paired statistics against the second real take. It is the experiment the README already names as decisive.
10. **Blur matching from the raw source (GPU, medium).** Downscale the original file to the drawn size, then normalise once; also centre-crop reals to the fakes' aspect ratio.
11. **Normalise surprise per clip (GPU, small).** Report predictor error divided by copy-last error, so content difficulty and frame interval cancel in part; repeat the 02 sanity check on 20 clips, with fp32 on a subset.
12. **Explain the vflip anomaly (GPU, small).** Run vflip on 50 Vript clips and on horizontally flipped clips; if hflip behaves like the original and vflip is lower, write down what the score is reading.
13. **Pipeline tests (hours).** RAFT plus mask on the toy ball must give the right sign of `vacc_med` and the stated direction of `jump_rel`, or the feature description changes; tests for `decimated_fps`, `view_frames` frame counts and fps, `topic_of` negatives, the Nexar window containing the event, and a bootstrap test that fails loudly below about 10 clusters per class.
14. **Reproducibility (one hour).** Track the notebook sources and the builder, commit `embed.py`, add a lock file, put a short code hash in the cache keys, and keep heavy GIFs out of the committed notebooks.
15. **Seeds (CPU, minutes).** Five seeds for the GRU and transformer and a fold-level spread before any "does not beat" sentence.
16. **Teaching (hours).** After each result table add a short "what we saw" cell with the numbers; in notebook 01 show true-flow and RAFT-flow features side by side on the toy ball and say that RAFT loses gravity; add a one-picture explanation of AUC below 0.5; add a cell that shows a common-view filmstrip of a Nexar clip so the reader sees what the model sees.

## 5. README Findings: wrong or overstated

- `README.md:150` "Brackets are 95% cluster-bootstrap CIs over scenes." They are the range of the three per-generator AUCs (P1). VERIFIED.
- `README.md:149` "the classifier never saw the generator it is scored on." True, but it saw the real sources it is scored on (P2). Add that sentence.
- `README.md:155` "Learned detectors catch these generators." Not shown apart from source recognition; the worst generator for the best probe is about 0.78.
- `README.md:156` "Nothing training-free does." Overstated in two ways: the test used one pooled Gaussian over four real sources, and raw surprise with its sign flipped is 0.71; the sign is consistent across all four real sources (0.22 to 0.34).
- `README.md:157` and `:190-191` "except on crash clips" and "crash is the one topic where format fails and surprise does not." The real crash clips do not show a crash and most fake ones show aftermath (P6); n is 24 fakes with no CI; "other" shows the same pattern (surprise 0.796, nuisance 0.615) and is not mentioned.
- `README.md:168` flow physics 0.726 is the better of two models; logistic regression gives 0.619 (P7). The "0.716 to 0.726 held" in `:177` is the same model choice.
- `README.md:178` "So the physics and surprise signals are not only resolution." Supported for surprise by the per-source signs. Not supported for flow physics: `acc_cv` is at chance against Nexar, and frame interval and aspect ratio are untested (P3, P5).
- `README.md:196` "Generated clips have a forward/reversed ratio closer to 1." Wrong as worded: the real median is 0.999 and the fake median is 1.002, so reals are closer to 1. The AUC 0.587 is Physics-IQ against everything else (P4). State n = 18 for the 83 to 100% figure.
- `README.md:196` "vflip is not a reliable control." It is reliably in the wrong direction (6 to 28% of clips), which is a finding in itself.
- `README.md:197` "Physics: acceleration regularity." Mostly a Physics-IQ low-motion effect (P5). The three crash features are 3 picks from 19 features times 8 topics, with 24 fakes and no CI.
- `README.md:202` "all score within ±0.006 of the real toy." Notebook 02 cell 13: smoke flicker is +0.0074 and smoke smooth +0.0071 on the max; ball pass-through is -0.0113 on the mean. Those shifts are 3 to 4 times the take-to-take noise (0.0025) and as large as the real-vs-fake median gap (0.0089). "Does not register" is too strong; "moves by about as much as real differs from fake, in no consistent direction, one seed" is what was measured.
- `README.md:204` "Temporal models do not beat frame pooling." One seed, about 50k parameters, DINOv2 CLS inputs that carry little motion; the ranges overlap fully. Say "no difference detected".
- `README.md:210` "Six of 8 maps are not explained by the architecture alone." Eight single frames and no threshold stated; say "correlation with the random-probe map is between -0.36 and 0.40".
- `README.md:16` "Every result table carries ... cluster-bootstrap CIs." The per-topic and per-generator tables in the README carry none.
- `README.md:10` "topic-matched dataset." Keyword-matched; many captions describe pictures, not events (P6).
