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

## Layout

```
src/pvd/   config  download  data  flow  masks  physics  features  jepa_surprise  stats  report  synthetic  viz
tests/     test_physics.py
notebooks/ 00-04 *.ipynb (executed, with figures and GIFs)
docs/      papers.md (reading digest)  ideas.md (ideas ledger)  media/ (GIFs)
scripts/   run_notebooks.py  show_outputs.py
```

## Citation for the Nexar clips

Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction.

## Findings

Full run on 2026-11-21 (Mac M4 Pro, MPS), 625 clips: 433 real, 192 generated (3 generators × 8 topics × 8 clips).
All CV numbers are leave-one-generator-out: the classifier never saw the generator it is scored on.
Brackets are 95% cluster-bootstrap CIs over scenes.
One seed, one small dataset: read the CIs, not the point values.

### Short answer

Learned detectors catch these generators, and so do surprise features.
Nothing training-free does: without fakes in training, physics and surprise are at chance.
Format (resolution, sharpness) still explains much of what any method learns, except on crash clips.

| detector (notebook) | AUC [95% CI] |
|---|---|
| V-JEPA 2 pooled tokens + linear probe (04) | **0.891** [0.78, 0.99] |
| all features, logistic regression (03) | 0.790 [0.60, 0.91] |
| ReStraV trajectory geometry (04) | 0.782 [0.62, 0.97] |
| DINOv2-S mean CLS probe (04) | 0.771 [0.67, 0.87] |
| nuisance only: resolution, sharpness, brightness, contrast, high-frequency fraction (03) | 0.765 [0.59, 0.92] |
| surprise features, logistic regression (03) | 0.745 [0.58, 0.86] |
| DINOv2 frame detector, mean pool / GRU / temporal transformer (04) | 0.735 / 0.721 / 0.689 |
| flow physics, gradient boosting (03) | 0.726 [0.64, 0.84] |
| physics + surprise (03) | 0.683–0.721: no gain over either alone |
| zero-shot Mahalanobis, physics or surprise (03) | 0.51–0.54: chance |
| zero-shot Mahalanobis, nuisance only (03) | 0.704 [0.61, 0.80] |

### What the 83 UCF-Crime CCTV clips changed

They were added to break "real = high resolution".
Resolution alone fell from AUC 0.003 (542 clips, before) to 0.194 (after); on crash clips it is 0.59.
Nuisance-only CV fell from 0.877 to 0.765; flow physics (0.716 → 0.726) and surprise (0.725 → 0.745) held.
So the physics and surprise signals are not only resolution.

Per topic (global logistic-regression scores, split by topic, no CIs; crash n = 98 with 24 fakes):

| topic | flow physics | surprise | nuisance only |
|---|---|---|---|
| crash | 0.535 | **0.740** | 0.514 |
| falling_rigid | 0.731 | 0.844 | 0.907 |
| liquid | 0.644 | 0.749 | 0.936 |
| gas | 0.695 | 0.706 | 0.783 |
| people / animals / vehicles | 0.50 / 0.53 / 0.48 | 0.64 / 0.73 / 0.65 | 0.69 / 0.82 / 0.73 |

Crash is the one topic where format fails and surprise does not.
On every other topic nuisance features match or beat both signal families.

### What separated real from generated

* **Generated clips are less surprising than real ones, not more.** Raw surprise gives AUC 0.29 [0.15, 0.50] (below 0.5 = fakes score lower), on every topic and on CogVideo (0.15) and SVD (0.20); ModelScope is at chance (0.51). HYPOTHESIS: generated motion is smoother and simpler, so it is easier to predict. This is the opposite of "physics errors cause surprise". The classifiers use it with the sign flipped, which needs fakes in training; that is why zero-shot fails.
* **Arrow of time.** Real lab clips are less surprising forwards than reversed in 83–100% of clips across all 5 sensitivity settings, and less than shuffled in 89–100%. Generated clips have a forward/reversed ratio closer to 1 (AUC 0.587 [0.51, 0.66]). Upside-down (vflip) is not a reliable control: the original is below it in only 6–28% of real clips.
* **Physics: acceleration regularity.** `acc_cv` (spread of acceleration along trajectories) is lower in generated clips, AUC 0.35, and is the top flow feature in the classifier. Crash-specific features (vorticity peakedness 0.70, relative acceleration 0.64, velocity jumps 0.63) separate real from fake crashes as single features but do not survive the global classifier (crash flow-physics CV 0.535).
* **Generators differ.** Physics + surprise CV: CogVideo 0.787, ModelScope 0.684, SVD 0.578. SVD animates a real first frame and is the hardest.

### What did not work

* **Toy fakes do not move V-JEPA surprise.** A ball passing through the floor, teleporting or floating, and smoke that sinks or swims, all score within ±0.006 of the real toy (0.476–0.494). The model does not register these violations on synthetic renders.
* **Advection residual (texture swimming) measures the source, not fakeness.** It separates the two real sources (Physics-IQ vs Vript, AUC 0.78) better than real vs fake (0.62).
* **Temporal models do not beat frame pooling** on DINOv2 features (GRU 0.721, transformer 0.689 vs mean pool 0.735).
* **Combining physics and surprise does not help** (0.683–0.721 vs 0.726 and 0.745 alone).
* **The heuristic motion mask** overlaps Physics-IQ's object masks poorly (IoU about 0.05).

### Explainability checks

* Grad-CAM against a randomised-weights probe: correlation −0.36 to 0.40 over 8 clips. Six of 8 maps are not explained by the architecture alone; real/vehicles (0.40) and fake/falling_rigid (0.27) partly are.
* The hidden-cut control spikes surprise at the cut, so the per-window curve localises time-discontinuities.
* Spatial surprise heatmaps show where prediction failed, not where something was manipulated.

### Caveats

* 8 clips per generator and topic; per-topic numbers have no CIs and are noisy.
* Three generators, all 2023–2024 vintage, at 256 px or less. Current generators (Veo, Sora, Kling) are not tested: GenVidBench's Sora and Kling folders have no captions.
* Real clips come from 4 sources with different formats; source still leaks (see the advection result).
* The experiment that would decide is matched image-to-video fakes from Physics-IQ switch frames (`data/generated_matched/`); it has not been run.
