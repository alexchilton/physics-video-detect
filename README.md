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

Pending the full run.
