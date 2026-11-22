# Data manifest: where every part of `data/` lives

Written 2026-11-22 when the local copy of this repo was removed from the Mac (Alex: view the repo on GitHub, the data on Drive).
Drive root: `gdrive:datasets/deepfake/` (rclone remote `gdrive`, private).
Restore one item: `scripts/fetch_data.sh <name>` (copies from Drive into `data/` and unpacks archives); `scripts/fetch_data.sh all` restores everything (~170 GB).
Every Drive copy below was checked with `rclone check --size-only --one-way` (0 differences) before the local delete.

## In git (this repo)

Small files the notebooks read directly, force-added although `data/` is gitignored (commit 82321ba):
`data/wild/` (the haggis reel for wild 01), `data/generated_matched/` (the 12 matched SVD fakes), `data/cache/features/`,
`data/wavefake/features/`, `data/synthbuster/features/`, `data/in_the_wild/features/`, `data/genimage/features/`, `data/wavefake/subset_ids.txt`.

## On Drive: original datasets (archives as downloaded)

| `data/` folder | Drive path | What is there | Notes |
|---|---|---|---|
| asvspoof | asvspoof/ | LA.zip 7.6 GB, PA.zip 17.7 GB | PA FLAC: decode with ffmpeg (HANDOFF section 6) |
| audioseal | audioseal/ | generator_base.pth, detector_base.pth | load with pvd.watermark.safe_load |
| celebdf | celebdf/ | Celeb-DF-v2.zip, Celeb-DF.zip | no galleries of real people (ethics rule) |
| dfdc | dfdc/ | deepfake-detection-challenge.zip 4.4 GB (unpacks to data/dfdc/x) | |
| dfdc winner weights | dfdc_winner/final_555_b7 (and _derived/dfdc_models: final_111_b7, final_555_b7, YuNet) | B7 checkpoints, read from data/dfdc/models | weights-only load (pvd.dfdc.load_winner) |
| ffpp | ffpp/ | the FF++ download as on disk (11 GB) | access is form-gated: never share |
| ffpp_benchmark | ffpp_benchmark/ | faceforensics_benchmark_images.zip | |
| genimage | genimage/ | tiny-genimage.zip, unbiased-tiny-genimage.zip | |
| in_the_wild | in_the_wild/ | release_in_the_wild.zip 8.2 GB | |
| lavdf | lavdf/ | LAV-DF.tar 25.6 GB | |
| ljspeech | ljspeech/ | LJSpeech-1.1.tar.bz2 | |
| raw | raw/ | genvidbench (rar archives), vript, nexar, ucf_crime, physics_iq | |
| synthbuster | synthbuster/ | synthbuster.zip 12.4 GB | |
| wavefake | wavefake/ | generated_audio.zip 27 GB, subset_members.txt | the subset used is subset_ids.txt (in git) |

## On Drive: our own derived files (`_derived/`)

| `data/` path | Drive path | Size |
|---|---|---|
| clips/ (incl. svd_format) | _derived/clips | 473 MB |
| asvspoof/features/ | _derived/asvspoof_features | 387 MB |
| cache/ (flow, emb, rppg, launder, lavdf, surprise, voice_launder, features) | _derived/cache | 6.1 GB |
| dfdc/crops/ | _derived/dfdc_crops | 9.0 GB |
| dfdc/models/ | _derived/dfdc_models | 509 MB |
| cifar10/, weights/ (cnndetection), c2pa_testfiles/ | _derived/public/ | ~1 GB (public downloads, kept so no link can die) |

## On Drive: untracked results (`_untracked/`)

`outputs/` (157 files), `scratch/` (61), `logs/` (102): everything gitignored outside `data/` except `.venv` (rebuild with the extras in HANDOFF section 7).
