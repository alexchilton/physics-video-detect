# physics-video-detect

Can physical-plausibility signals tell real smoke and fluid video from AI-generated video?
This repo tests two signal families on a small, matched dataset, with honest statistics:

1. **Optical-flow physics statistics**: energy spectrum vs Kolmogorov −5/3, vorticity and divergence tails, advection residual ("texture swimming"), temporal flicker, buoyancy.
2. **V-JEPA 2 "surprise"**: how badly a video world model predicts the latent future of the clip (Garrido et al. 2025), with time-reversed, flipped and shuffled controls on every clip.

It is an exploration, not a production detector.
Every result table carries effect sizes, cluster-bootstrap CIs and **nuisance baselines** (sharpness, resolution, brightness), because format alone separates the public datasets.

## Setup

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv/bin/python -e .
.venv/bin/python -m ipykernel install --user --name pvd --display-name "pvd (py3.11)"
.venv/bin/python -m pytest -q                      # 15 physics tests on fields with known answers
```

Device selection is automatic: CUDA, then Apple MPS, then CPU.
Measured on an M4 Pro (MPS): RAFT-large 0.32 s per frame pair at 256 px; V-JEPA 2 ViT-g/256 about 1.6 s per window, 2.9 GB peak memory.
`ffmpeg` and `bsdtar` (libarchive) must be on the PATH. macOS ships bsdtar; on Linux use `apt install libarchive-tools`.

## Data

```bash
.venv/bin/python -u -m pvd.download all            # Physics-IQ (1.7 GB) + GenVidBench subset (about 13 GB of archives)
```

| source | label | what | access |
|---|---|---|---|
| Physics-IQ testing split, 16 fps | real | 16 fluid/thermo scenes × 3 cameras × 2 takes (96 clips) + 50 other scenes, centre camera, 2 takes (100 clips) | public GCS bucket, no login |
| GenVidBench Pair1 `ms.rar`, Pair2 `cogvideo.rar`, `svd.rar` | fake | caption-keyword matches, quota 20 gas / 20 liquid / 15 non-fluid per generator (165 clips) | HF `jian-0/GenVidBench`, not gated, CC-BY-NC-SA terms |
| `data/generated_matched/<generator>/<id>_*.mp4` | fake | **your** image-to-video continuations of Physics-IQ switch frames | you make these |

Not used, and why:
* GenVideo-100K (ModelScope, 230 GB) ships no captions, so keyword filtering is impossible without downloading whole tarballs.
* GenVidBench Sora (51 clips) and Kling (263 clips) have no captions; Sora file names are titles, and none matches the keyword list.
* GenVidBench real counterparts (Vript, 49 GB) were left out to fit the download budget.

Everything is re-encoded the same way (≤ 5 s, 512 px short side, H.264 CRF 23) with **integer-only fps decimation**.
See notebook 00 for why duplicated or unevenly dropped frames would create fake flicker.

### Your own matched fakes

1. Pick a switch frame from `data/raw/physics_iq/switch-frames/` (notebook 00 shows the fluid ones).
2. Generate a ~5 s continuation with any image-to-video model.
3. Save it as `data/generated_matched/<generator>/<4-digit id>_anything.mp4`, for example `data/generated_matched/veo3/0139_smoke.mp4`.
4. Rerun `python -c "from pvd import data; data.build_manifest()"`. The clip is paired with the real take of that scene.

### The suspicious clip

```bash
PVD_SUSPICIOUS=/path/to/clip.mp4 python scripts/build_notebooks.py 00 --execute   # then 02 and 03
```

Without it, a toy smoke clip with "swimming" texture stands in.

## Run order

Notebooks are generated from `notebooks/src/*.py`. Edit those, not the `.ipynb` files.

```bash
python scripts/build_notebooks.py --execute                  # QUICK (default): ~12 clips per notebook, minutes
PVD_QUICK=0 python scripts/build_notebooks.py --execute      # full run
```

| notebook | what it does | main outputs |
|---|---|---|
| `00_data` | manifest, format confounds, take-1/take-2 pairs, switch frames, single-clip ingest | `data/manifest.csv` |
| `01_optical_flow_physics` | toy fields with known answers, toy smoke + 4 fakes, RAFT vs Farnebäck, mask IoU, feature table, noise floor | `outputs/01/` |
| `02_vjepa_surprise` | predictor sanity check, controls, hidden-cut example, heatmap videos, ROC/AUC, distance ablation, sensitivity sweep | `outputs/02/` |
| `03_combine_and_compare` | leave-one-generator-out CV, nuisance baseline, zero-shot Mahalanobis, per-generator table, single-clip report | `outputs/03/` |
| `04_baseline_gradcam` | DINOv2 probe, ReStraV trajectory geometry, V-JEPA probe, Grad-CAM + sanity check, attention rollout, patch-PCA | `outputs/04/` |

Caches: `data/cache/flow/`, `data/cache/surprise/`, `data/cache/features/`, `data/cache/emb/`. Delete one to recompute it.

## Layout

```
src/pvd/   config  download  data  flow  masks  physics  features  jepa_surprise  stats  report  synthetic  viz
tests/     test_physics.py
notebooks/ src/*.py (sources)  *.ipynb (generated)
docs/      papers.md (reading digest)  ideas.md (ideas ledger)
scripts/   build_notebooks.py  show_outputs.py
```

## Findings

Pending the full run.
