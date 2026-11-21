# Ideas ledger

One line per mechanism: what it is, where it came from, and whether we could have derived it, from what.
Status: `done` (in a notebook), `open` (not started), `null` (tested, did not help, with its number).

## From the papers (see `docs/papers.md`)

- Latent prediction error as a plausibility signal (Garrido 2025). Derivable: yes, the V-JEPA training loss is already a prediction error. Status: done (02).
- Cosine distance instead of L1 (Yuan 2026). Derivable: no; it needs a test. Status: done as an ablation in 02 (`jepa_cos_*`).
- Max over windows for a single clip, mean for paired comparisons (Garrido). Derivable: only after seeing that pairs cancel clip-level offsets. Status: done (both reported).
- Representation straightening, real video has straighter latent trajectories (ReStraV). Derivable: partly, from "real motion is smooth in latent space". Status: done (04).
- ReStraV is blind to time reversal, surprise should not be. Derivable: yes, turning angles are symmetric under reversal. Status: done (04 toy, 02 reversed control).
- Second real take as the 100-point reference (Physics-IQ). Derivable: yes, from needing a noise ceiling. Status: done (take-1 vs take-2 noise floor in 01, 02).
- JEPA-SCORE, density from encoder-Jacobian singular values. Derivable: no, it needs the anti-collapse theory. Status: open (cost: Jacobian SVD per frame; measure first).
- Re-plot Garrido's IntPhys surprises as a reference curve. Status: open (check that the repo archive holds raw surprises).
- Noise-stream fusion beside a semantic backbone (MoE-JEPA). Derivable: yes, generators leave high-frequency traces. Status: open; our `img_hi_frac` nuisance feature is a crude version.

## From public notebooks

- mpwolke, "ucf-crime-mobilenet" (Kaggle, 2026-11-18): frame-level crime-type classifier, ImageNet MobileNetV2 with the last 50 layers unfrozen, on UCF-Crime frames. Derivable: yes, it is the standard frame-detector family. It has no results (training never finished) and splits train/test by FRAME, so frames of one video sit on both sides. Taken from it: the dataset layout and the idea of low-resolution real CCTV clips. Status: null for this copy. The 'limited' upload holds about 1 frame per second (RoadAccidents001: 46 frames, CCTV timestamp 00:16:4x to 00:17:2x), renumbered 1..N; motion features and surprise need continuous video, so it is not used.

## From the DFDC winners (see `dfdc/docs/winners.md`)

- Landmark blackout: hide the eyes, mouth or nose at random during training (1st place). Derivable: yes, from "the model will use the easiest artefact; remove it". Status: done in `dfdc/` 02 (measured there). For the main project: the analogue is masking the moving object so a detector cannot read the object's look instead of its motion; open.
- Mixup of each fake with its own original, label = mixing weight (3rd place). Derivable: yes, once you have pairs that differ only in the manipulation. Status: shown in `dfdc/` 01. For the main project it needs matched image-to-video fakes (switch frames); open, same blocker as below.
- Crop fakes with the ORIGINAL's face boxes so detector jitter cannot differ between classes (1st and 5th place). Derivable: yes, from "the same preprocessing for both classes" (our own nuisance rule). Status: done for the swap-region test in `dfdc/` 02-03.
- Confident-frame averaging and sharpen-and-weight aggregation, tuned to log loss (1st, 3rd, 4th place). Derivable: partly; the need follows from log loss, the exact thresholds were tuned on the public board. Status: compared in `dfdc/` 02.
- Attention-chosen dropping (WS-DAN, 2nd place). Derivable: no, it needs the fine-grained-classification literature. Status: described only.
- Temporal models added little; 3D convolution slightly helped, LSTMs failed (2nd, 3rd, 5th place). Derivable: no; a measured result. Relevant to our 04 result (GRU and transformer no better than pooling).
- A header field (`display_aspect_ratio`) leaked the label (zaharch public notebook). Derivable: yes, from the same reasoning that gave our nuisance baseline. Status: measured on the sample in `dfdc/` 01; our own `native_fps` leak (AUC 0.000) is the same kind of thing.
- The private set's real-internet half scored near a coin for every team (paper Table 2). Derivable: yes, it is the leave-one-source-out question. Status: our 03 section 2b now measures it for non-face video.

## From the review (`docs/review_fable_2026-11-21.md`)

- With 3 generators a cluster bootstrap over generators is the min-max of 3 numbers. Derivable: yes, from counting clusters. Status: done (per-generator AUCs + clip-level CI; warning in `bootstrap_ci`).
- Leave-one-real-source-out: probes may recognise the physics lab instead of fakes. Status: done (03 section 2b, 04 section 3a).
- Format leaks beyond resolution: native fps, duration, effective fps. Status: done (nuisance set widened).
- Nexar windows did not contain the crash; topic labels did not select events. Status: done (event-centred windows, hand audit in `pvd/audit.py`).
- The motion mask was 84 % background, so trajectory features measured almost nothing. Status: fixed and tested (`tests/test_physics.py`).
- Matched image-to-video fakes from Physics-IQ switch frames with open SVD: removes content, camera, resolution and frame-rate confounds at once. Status: open; needs GPU time (proposal pending).

## Our own

- The HF `VJEPA2Model.forward` leaks the future into the context tokens; encode the context alone. Derived from reading `modeling_vjepa2.py`. Status: done; check on paper-smoke: two-pass L1 0.493, leaky one-pass 0.503.
- Integer-only fps decimation: duplicated or unevenly dropped frames create fake flicker at fps/2. Derived from the flow definition. Status: done (00).
- A common view (8 fps, 14 frames, 256 px) so max-over-windows does not grow with clip length. Derived from max being monotone in the number of windows. Status: done.
- Nuisance baselines (sharpness, resolution, brightness) in every results table. Derived from the 4K-real vs 256-px-fake format gap. Status: done (01, 03).
- The same heuristic mask for real and fake; Physics-IQ masks only score it. Derived from "a mask that exists only for one class is a label". Status: done (01).
- A toy smoke simulator with four fakes, each breaking one law (swim, flicker, smooth, sink), gives every feature a known answer. Status: done (01, 02).
- A hidden-cut control (play frames 0–39, then jump to 64) as an IntPhys-style teleport on real footage. Status: done (02).
- Saliency sanity check: Grad-CAM with permuted probe weights (Adebayo 2018). Status: done (04).
- Blur-matching: degrade real clips to each generator's native resolution and blur, then re-measure, to remove the sharpness confound directly. Status: open; cheapest next test of whether physics survives without format.
- Matched image-to-video fakes from Physics-IQ switch frames: the experiment that actually decides. Status: open (needs your generated clips).
- Low-resolution real clips (UCF-Crime CCTV, 320x240: RoadAccidents, Explosion, Arson, Normal_Videos) to break the "real = high resolution" confound across topics. Derived from the 01 result that resolution alone separates real from fake (AUC 0.003). Status: done (83 original 30 fps clips by HTTP range read); resolution AUC 0.003 -> 0.194, nuisance CV 0.877 -> 0.765, physics 0.716 -> 0.726, surprise 0.725 -> 0.745; on crash, surprise CV 0.740 vs nuisance 0.514.
- Event window from the frame-difference peak, for long unannotated clips. Derived from needing the 5 s that contain the crash. Status: open (only useful with the original 30 fps videos).

## FaceForensics++ (access granted 2026-11-21)

- Per-method difficulty on the FF++ hidden benchmark: Deepfakes is near 1.000 for most entries, NeuralTextures is the floor (0.72 for a plain EfficientNet-B7 entry vs 0.967 for #1). NeuralTextures re-renders only the mouth region and swaps no identity, so a detector tuned to blend boundaries has little to find. Could we have derived it: yes, from the face-swap diagram in dfdc 01 (the difference map lives on the blend border; a mouth-only re-render has no border around the face). Status: planned as the teaching point of the FF++ tutorial (benchmark table read 2026-11-21).
- Cross-dataset transfer: the DFDC 1st-place B7, unchanged, scored per FF++ method at c23 and c40. Status: planned; FF++ c23 download running.
- Hidden-label test: predict the 1,000 benchmark images; Alex decides whether to submit. Status: needs the benchmark-image URL from the email.

## LAV-DF (downloaded 2026-11-21; test split extracted, 26,100 videos)

- Cheapest numbers first, from the metadata alone: duration separates real from fake with AUC 0.632 (median 6.1 s real vs 7.6 s fake), bytes per second with AUC 0.605 (fakes lower). A fake segment is a median 0.66 s of replaced words and covers 8.3% of a fake video, so a detector that only reads the file length already beats chance. Could we have derived it: yes, content-driven word replacement changes the sentence length. Status: measured; goes into the LAV-DF tutorial's section 0 with a duration-matched comparison.
- Test-split classes are balanced: 6,906 real, 6,452 video-only fake, 6,373 audio-only fake, 6,369 both. A per-class table shows whether a video detector misses the audio-only fakes (it should: their pixels are untouched). Status: planned.
