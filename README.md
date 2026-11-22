# physics-video-detect

Can physics and motion errors tell real video from AI-generated video when there is no face in the frame?
Examples: a car crash, a falling ball, a dog running, smoke rising, water pouring.

Generated video often fails in recognisable ways.
Objects float instead of falling.
They teleport, pass through each other, or change shape and colour.
Textures "swim" instead of moving with the scene.
This repo measures such errors with two training-free signal families and compares them with standard learned detectors, on a small, topic-matched dataset with honest statistics:

1. **Optical-flow physics statistics**: trajectory acceleration (gravity) and velocity jumps (collisions, teleports), advection residual (texture swimming), temporal smoothness and flicker, plus fluid-specific spectra, vorticity tails and buoyancy.
2. **V-JEPA 2 "surprise"**: how badly a video world model predicts the latent future of the clip (Garrido et al. 2025), with time-reversed, flipped and shuffled controls on every clip.

It is an exploration, not a production detector.
Every result table carries effect sizes, cluster-bootstrap CIs and **nuisance baselines** (sharpness, resolution, brightness), because format alone can separate public datasets.

## Architecture

![system overview](docs/diagrams/system_overview.png)

More diagrams in `docs/diagrams/`: [RAFT](docs/diagrams/raft.png), [flow features](docs/diagrams/flow_features.png), [V-JEPA surprise](docs/diagrams/vjepa_surprise.png), [CV folds](docs/diagrams/cv_folds.png), [learned detectors](docs/diagrams/sequence_models.png).
Sources are Graphviz `.dot` files; render with `dot -Tpng x.dot -o x.png`.

## Clip gallery

Notebook 00 writes one GIF per topic: a real clip next to one clip from each generator. They are copied here after each run.

| topic | real vs generated (ModelScope, CogVideo, SVD) |
|---|---|
| crash | ![crash](docs/media/gallery_crash.gif) |
| falling_rigid | ![falling](docs/media/gallery_falling_rigid.gif) |
| gas | ![gas](docs/media/gallery_gas.gif) |
| vehicles | ![vehicles](docs/media/gallery_vehicles.gif) |
| liquid | ![liquid](docs/media/gallery_liquid.gif) |
| people | ![people](docs/media/gallery_people.gif) |
| animals | ![animals](docs/media/gallery_animals.gif) |

SVD is image-to-video: it animates a **real** first frame (from HDVG web video), so its first frame can be real footage, news tickers included.
Only the motion after it is generated.

## How the field usually does it, and where this repo sits

| family | idea | in this repo |
|---|---|---|
| frame detector + pooling | CNN/ViT on single frames (often frozen CLIP/DINOv2 + linear head), mean or max over frames | notebook 04 |
| CNN/ViT + RNN | per-frame features read by an LSTM/GRU | notebook 04 (DINOv2 + GRU) |
| spatiotemporal backbones | 3D CNNs, video transformers (TimeSformer, VideoMAE), DeMamba | notebook 04 (tiny temporal transformer) |
| motion branch | optical flow fed to a second network | notebook 01, as hand-built physics features |
| low-level traces | frequency spectra, noise residuals, VAE reconstruction error | partly: `img_hi_frac`, `sharpness` nuisance features |
| training-free scores | trajectory geometry (ReStraV), world-model surprise, likelihood | notebooks 02 and 04 |

The table comes from my reading; `docs/papers.md` has the papers that were actually checked.
The common weakness is **unseen generators**: supervised detectors learn the generators and the formats they were trained on.
Training-free physics and surprise scores need no fakes from the generator, which is why they are worth testing.

## Explainability

| notebook | what explains the decision |
|---|---|
| 01 | per-pixel physics maps: vorticity, advection residual (where texture swims), trajectory plots; toy fakes showing which feature catches which error |
| 02 | surprise curves over time (a hidden cut spikes exactly at the cut), spatial surprise heatmap GIFs labelled "prediction error, not manipulation location" |
| 03 | exact per-feature contributions to the classifier's log-odds for a single clip; permutation importance |
| 04 | Grad-CAM (with a randomised-weights sanity check), Grad-CAM over time as GIFs, attention rollout, patch-PCA |

## Setup

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -e .
.venv/bin/python -m ipykernel install --user --name pvd --display-name "pvd (py3.11)"
.venv/bin/python -m pytest -q                      # 16 physics tests on fields with known answers
```

Device selection is automatic: CUDA, then Apple MPS, then CPU.
Measured on an M4 Pro (MPS): RAFT-large 0.32 s per frame pair at 256 px; V-JEPA 2 ViT-g/256 about 1.6 s per window, 2.9 GB peak memory.
`ffmpeg` and `bsdtar` (libarchive) must be on the PATH. macOS ships bsdtar; on Linux use `apt install libarchive-tools`.

## Data

```bash
.venv/bin/python -u -m pvd.download all     # Physics-IQ 1.7 GB, GenVidBench ~13 GB of archives, Nexar 0.5 GB, Vript 10 GB stream
```

| source | label | what | access and terms |
|---|---|---|---|
| Vript (via GenVidBench) | real | web scenes with captions and semantic labels; first 10 GB of the 49 GB archive streamed (4,645 clips), 20 per topic kept | HF `jian-0/GenVidBench`, not gated |
| Nexar Collision Prediction | real | dashcam collisions and near-misses; the 5 s around the annotated event (30 clips) | HF mirror `akhil0790/nexar_collision_prediction`; Nexar Open Data License: attribution, no use to *create* manipulated media |
| Physics-IQ testing split | real | lab physics: collisions, falling objects, liquids, flames (180 clips, 2 takes) | public GCS bucket, CC-BY 4.0 |
| GenVidBench ModelScope, CogVideo, SVD | fake | 8 clips per generator and topic (192 clips) | HF `jian-0/GenVidBench`, CC-BY-NC-SA |
| `data/generated_matched/<generator>/<id>_*.mp4` | fake | **your** image-to-video continuations of Physics-IQ start frames | you make these |

Topics are assigned from the caption and the semantic object label: crash, gas, liquid, falling_rigid, people, animals, vehicles, other.

Data problems found and handled:
* 40 of 198 Physics-IQ take-2 files are byte-identical copies of take 1 in the public bucket; they are dropped. In the HF "Physics-IQ-Verified" release, all 198 pairs share one LFS hash (metadata only, files not downloaded).
* The 10 GB Vript sample contains no real crash; crash words matched a gopher and an unfocused close-up. Real crashes come from Nexar.
* GenVideo-100K (230 GB) ships no captions; GenVidBench's Sora and Kling folders have no captions. Neither is used.

Everything is re-encoded the same way (≤ 5 s, 512 px short side, H.264 CRF 23) with **integer-only fps decimation**.

### Your own matched fakes

1. Pick a switch frame from `data/raw/physics_iq/switch-frames/` (notebook 00 shows examples). Do not use Nexar frames: its licence forbids creating manipulated media from them.
2. Generate a ~5 s continuation with any image-to-video model.
3. Save it as `data/generated_matched/<generator>/<4-digit id>_anything.mp4`, for example `data/generated_matched/veo3/0139_smoke.mp4`.
4. Rerun `python -c "from pvd import data; data.build_manifest()"`.

### The suspicious clip

```bash
PVD_SUSPICIOUS=/path/to/clip.mp4 python scripts/run_notebooks.py 00   # then 02 and 03
```

Without it, a toy ball that passes through the floor stands in.

## Run order

```bash
python scripts/run_notebooks.py               # QUICK (default): ~16 clips per notebook
PVD_QUICK=0 python scripts/run_notebooks.py   # full run
```

| notebook | what it does |
|---|---|
| `00_data` | manifest, topics, format confounds, clip gallery GIFs, take-1/take-2 pairs, switch frames, single-clip ingest |
| `01_optical_flow_physics` | toy fields with known answers, toy ball + smoke with fakes, RAFT vs Farnebäck, mask check, features per topic, source control, noise floor |
| `02_vjepa_surprise` | predictor sanity check, controls, hidden-cut example, toy fakes, heatmap GIFs, ROC/AUC, distance ablation, sensitivity sweep |
| `03_combine_and_compare` | leave-one-generator-out CV, nuisance baseline, zero-shot Mahalanobis, per generator and topic, single-clip report |
| `04_baseline_gradcam` | DINOv2 probe, ReStraV geometry, V-JEPA probe, frame pooling vs GRU vs temporal transformer, Grad-CAM + sanity check, rollout, patch-PCA |
| `05_one_off_clip` | one clip arrives: train on everything, score unseen Sora and Kling clips at a 10% false-alarm threshold; blur-matched reals; a one-clip report |

## Layout

```
src/pvd/   config  download  data  flow  masks  physics  features  jepa_surprise  stats  report  synthetic  viz
tests/     test_physics.py
notebooks/ 00-05 *.ipynb (executed, with figures and GIFs); notebooks/src/ their sources
docs/      papers.md (reading digest)  ideas.md (ideas ledger)  media/ (GIFs)
scripts/   run_notebooks.py  show_outputs.py
```

## Citation for the Nexar clips

Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction.

## More deepfake tutorials in this repository

**Start here:** [`docs/overview.md`](docs/overview.md) is a one-page summary of what we measured, with one picture per finding.

| folder | topic | headline result |
|---|---|---|
| [`dfdc/`](dfdc/README.md) | face swaps: the Kaggle Deepfake Detection Challenge, a miniature 1st-place pipeline, the real winning model, and the same model on FaceForensics++ and Celeb-DF | the winner catches identity swaps (AUC 0.94-0.97) and is at chance on expression re-enactment (0.54-0.57) and on fully generated people (Sora 0.47); real FF++ faces show no measurable pulse, so rPPG cannot separate real from fake there |
| [`voice/`](voice/README.md) | synthetic and replayed speech: ASVspoof 2019 LA and PA | leading silence alone matches the LFCC baseline on LA (EER 16.1% vs 17.1%); a synthetic-speech detector is at chance on replay (AUC 0.46) |
| [`images/`](images/README.md) | AI-generated images: GenImage's format and size leaks, a CLIP probe | "PNG or not" scores AUC 1.000; the CLIP probe keeps 0.926 after equalising format and size |
| [`av/`](av/README.md) | audio-visual fakes: LAV-DF, a few words replaced in audio, mouth or both; lip-sync from scratch | clip length alone gives AUC 0.63; re-rendered mouths are *too well* synced to new audio (0.60 vs 0.14), so a "low sync = fake" rule misses them |
| [`provenance/`](provenance/README.md) | content credentials (C2PA): sign, tamper, re-save, strip | one flipped bit gives "Invalid", but a re-save, a screenshot or a 10-line strip gives "no credential": a missing credential proves nothing |
| [`attacks/`](attacks/README.md) | adversarial noise: an invisible pixel change that flips a detector; reproductions of the classic attack papers | a change of 1 grey level of 255 flips 100% of the DFDC winner's fakes to "real"; random noise of the same size flips 0% |
| [`wild/`](wild/README.md) | single clips from the internet, one at a time: a Facebook "wild haggis" reel | the detector flags only the last 5 s (96th percentile of real clips); the evidence leans AI but is not conclusive |
| [`industry/`](industry/README.md) | detectors as decisions: base rates, false alarms a bank can live with, costs against a call-back | the voice detector with AUC 0.91 catches 29% of fakes at a 0.01% false-alarm rate; 0.01% needs about 30,000 clean real examples to claim |

The ranked list of further topics (voice, video, image, watermarking, provenance, the industry) is in `docs/tutorial_ideas_fable_2026-11-21.md`.

## Findings

Full run on 2026-11-21 (Mac M4 Pro, MPS), after the fixes from the review in `docs/review_fable_2026-11-21.md`.
Training data: 625 clips (433 real from 4 sources, 192 generated by ModelScope, CogVideo and SVD).
One-off test: 98 clips from generators no detector saw (48 Sora, 50 Kling), and 433 blur-matched copies of the real clips.
Numbers are AUC (0.5 = chance, 1 = perfect).
With only three training generators, each result is reported per generator; brackets are bootstrap CIs over real scenes and single fake clips, i.e. noise *within* the generators we have.
One seed, small data: read the spread, not the third decimal.

### Short answer

* **The best detector is a learned video representation, not physics.** A linear probe on frozen V-JEPA 2 features catches unseen 2024 generators: AUC 0.97 (Kling image-to-video), 0.90 (Kling text-to-video), 0.88 (Sora). At a threshold that flags 10% of real clips it catches 96%, 68% and 54% of them.
* **Hand-built flow-physics features do not generalise.** With a new real source and a new generator held out together, they average AUC 0.50 (worst 0.21). On Sora and Kling they catch 0-10% at the same 10% false-alarm rate.
* **V-JEPA surprise sits in between**: 0.67 averaged over new-source-and-new-generator folds, 0.66-0.71 on Sora and Kling. Generated clips are *less* surprising than real ones, the opposite of the "physics errors surprise the world model" idea.
* **Nothing works without fakes in training.** Zero-shot (a density fitted on real clips only) is at chance for physics and surprise (0.47-0.49).
* **File format separates the training data perfectly** (frame rate alone: AUC 1.000), so every table carries a format-only row. That row collapses on Sora and Kling (0.15-0.20), because they are 30 fps and high-resolution like the real clips.

### Matched fakes (notebook 06, 2026-11-21)

SVD-XT continued 12 Physics-IQ switch frames; each fake has a real twin filmed from the same start.
Detectors are the probes of 05, trained without the 12 scenes.

| detector | fake > its twin, raw files | fake > its twin, real re-encoded to SVD's format | AUC, format-matched |
|---|---|---|---|
| format only | 12 / 12 | 8 / 12 | 0.538 |
| flow physics | 11 / 12 | 11 / 12 | 0.871 |
| surprise | 9 / 12 | 9 / 12 | 0.693 |
| DINOv2-S frames | 9 / 12 | 8 / 12 | 0.545 |
| V-JEPA 2 pooled tokens | 12 / 12 | 11 / 12 | 0.898 |

* Same first frame is not enough: SVD's file format alone separates the raw pairs perfectly. Re-encoding the real takes to 1024 x 576, 8 fps, 195 kb/s brings that row to chance.
* After that, V-JEPA and flow physics still win 11 of 12 pairs (binomial p = 0.006). Flow physics, at chance across sources in 03/05, works when content and camera are fixed.
* Caveat: 12 pairs, one seed, and SVD is a training generator. The matched test of an *unseen* image-to-video model is the next run.

### The one-off test (notebook 05)

Trained on all 625 clips, then scored on generators it never saw; the threshold is set on real clips only (10% false alarms).

| detector | Kling I2V AUC | Kling T2V AUC | Sora AUC | caught at 10% false alarms (I2V / T2V / Sora) |
|---|---|---|---|---|
| V-JEPA 2 pooled tokens + linear probe | **0.966** | **0.898** | **0.882** | 96% / 68% / 54% |
| DINOv2-S frame features + probe | 0.801 | 0.729 | 0.729 | 32% / 32% / 35% |
| surprise features | 0.710 | 0.680 | 0.658 | 20% / 20% / 42% |
| flow physics | 0.603 | 0.612 | 0.637 | 0% / 0% / 10% |
| ReStraV trajectory geometry | 0.424 | 0.402 | 0.632 | 0% / 8% / 23% |
| format only | 0.778 | 0.146 | 0.198 | 72% / 0% / 8% |

Caveats: the Sora clips are OpenAI's hand-picked demos; Kling clips are 50 random user clips; the real reference comes from the same 4 sources as training.

### Is it format, sharpness or source? (notebooks 03, 04, 05)

| check | V-JEPA probe | surprise | flow physics | format only |
|---|---|---|---|---|
| leave-one-generator-out | 0.889 | 0.751 | 0.646 | 1.000 |
| new real source AND new generator, mean of 12 folds (worst) | 0.790 (0.57) | 0.669 (0.44) | 0.502 (0.21) | 1.000 |
| blur-matched reals: CV AUC after matching | 0.869 | 0.744 | 0.652 | 1.000 |
| blur-matched reals flagged by the original model (10% = no effect) | 4% | 7% | 6% | 47% |
| without SVD (all clips at 7.5-8 fps) | not run | 0.688 | 0.686 | 1.000 |

Reading: the V-JEPA probe and surprise keep most of their score when the real source is new and when real clips are degraded to the fakes' resolution, so they are not just reading sharpness or recognising the physics lab. Flow physics does not survive a new source.
Per generator, surprise separates CogVideo (0.87) and SVD (0.79) but not ModelScope (0.59).

### What did not work, measured

* **Physics features as a detector.** After the mask fix, toy fakes are caught by the right feature (tests pass on the real pipeline), but on real data the features mostly recognise where a clip came from (0.50 when the source is new).
* **Crash detection.** After fixing the windows (the Nexar clips used to end before the crash) and auditing captions (9 of 24 "crash" fakes actually show a crash), crash AUC is 0.58 [0.34, 0.80] for flow physics and 0.61 [0.37, 0.82] for surprise: no evidence either way with 9 fakes. An earlier "surprise works on crashes (0.74)" claim is withdrawn.
* **The arrow-of-time and acceleration-regularity signals** were mostly Physics-IQ: against the other real sources they are near chance.
* **Temporal heads** on DINOv2 frames (GRU 0.722, transformer 0.708) do not beat mean pooling (0.735).
* **Toy physics violations** (a ball through the floor, sinking smoke) do not move V-JEPA surprise beyond the take-to-take noise.

### Explainability checks

* Grad-CAM against a randomised-weights probe: correlation -0.37 to 0.40 over 8 clips; 2 of 8 maps (real/vehicles 0.40, fake/vehicles 0.27) are partly explained by the architecture alone.
* Spatial surprise maps show where prediction failed, not where something was manipulated; there is no manipulation mask for fully generated video.
* The DFDC tutorial (`dfdc/`) tests Grad-CAM against a real ground truth (the face-swap difference map).

### What would decide it

Matched image-to-video fakes from the Physics-IQ start frames remove content, camera, resolution and frame-rate differences in one step: `scripts/generate_svd_matched.py` (SVD-XT, 12-scene pilot) is ready and runs when the GPU is free.
