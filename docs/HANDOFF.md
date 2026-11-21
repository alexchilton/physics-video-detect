# Handoff · 2026-11-21 evening

State of the deepfake tutorial work, written before a planned stop (2026-11-22, 10:00: Microsoft exam, all Claude sessions closed).
Read this first when resuming; then `git log --oneline | head -20`.

## 1 · What is finished and pushed

| folder | notebooks | headline |
|---|---|---|
| `notebooks/` (main project) | 00-05 | V-JEPA probe catches unseen Sora/Kling (AUC 0.88-0.97); flow physics does not generalise; README "Findings" |
| `dfdc/` | 01-04 | DFDC winner catches identity swaps (FF++ 0.94-0.97, Celeb-DF 0.96), not re-enactment (0.54-0.57) or generated people (Sora 0.47); 04 has one FF++ person with five fakes |
| `voice/` | 01-02 | leading silence alone EER 16.1% vs LFCC 17.1% (LA); PA: shortcut gone, LA->PA transfer AUC 0.46; FLAC decode fix |
| `images/` | 01 | "PNG or not" AUC 1.000 on GenImage; size leak 0.737 on "Unbiased"; CLIP probe 0.926 equalised |
| `industry/` | 01 | base rates; voice LFCC catches 29% at 0.01% FPR; ~30,000 clean reals needed to claim 0.01%; cost model vs call-back |

Each folder's README has the measured results. The main README has a table of all folders.

## 2 · In progress at the stop

| item | state | how to resume |
|---|---|---|
| **voice 03 AudioSeal attack lab** | source done (`voice/notebooks/src/03_audioseal_attack_lab.py`), quick run OK, full run (150 clips/attack) was executing | `PVD_QUICK=0 .venv/bin/python -u scripts/build_notebooks.py 03 --dir voice/notebooks --execute > logs/voice_nb03.log 2>&1`. The attack table caches to `outputs/voice03/attack_lab_150.csv` once complete; a killed run restarts that cell from zero (about 40 min CPU). Then write the voice README section and commit. |
| **D2 rPPG "does a deepfake have a pulse?"** | helper `src/pvd/rppg.py` done and tested; notebook NOT written yet | Measured so far (write these into `dfdc/notebooks/src/05_pulse.py`): toy 72 bpm recovered (73.8); POS finds an injected trace pulse >= 0.2 grey levels (9/10 videos) and nothing below; FF++ c23 and DFDC real faces show no pulse (face SNR = background SNR, about -4 dB); a 0.5-grey pulse written into pixels survives H.264 CRF 0/18/23/30 (4/4 found) and dies at CRF 40. Conclusion to test at scale: these sources carry < 0.2 grey levels of pulse, so "no pulse" cannot separate real from fake here. Plan: toy, sensitivity curve, real/fake SNR per FF++ method (paired), CRF ladder, background and frozen-frame negatives, lessons. |
| **SVD matched-fakes pilot** | 2 of 12 clips at 15:42 (`data/generated_matched/svd_xt/`), about 18 min/clip on MPS | resumable: `PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -u scripts/generate_svd_matched.py > logs/svd_pilot.log 2>&1` skips finished clips. After 12: rebuild the manifest, add the matched-fakes analysis to the main project (real Physics-IQ take vs SVD continuation of the same switch frame). Clip 0002 shows the ball floating back up into its clamp. |

## 3 · Data on disk (`data/`, about 200 GB; disk had 54 GB free at 15:45)

| folder | what | how it was obtained | terms |
|---|---|---|---|
| `asvspoof/` 48 GB | LA (7.6 GB zip) + PA (17.7 GB zip), both extracted, features cached | Edinburgh DataShare REST API | ODC-By |
| `lavdf/` 28 GB | LAV-DF.tar (25.6 GB) + extracted test split (26,100 videos) + metadata | HF gated `ControlNet/LAV-DF` (token in `~/.cache/huggingface`) | non-commercial research; VoxCeleb2 terms |
| `celebdf/` 21 GB | Celeb-DF v2 (zip + extracted) and v1 zip | Alex's browser download (Google Drive quota blocks gdown) | research only |
| `genimage/` 20 GB | Tiny + Unbiased Tiny GenImage, CLIP features | Kaggle | CC BY-NC-SA 4.0 |
| `dfdc/` 18 GB | DFDC train sample (400 videos), face crops cache, winner B7, YuNet | Kaggle competition (rules accepted) | competition terms |
| `ffpp/` 11 GB | FF++ c23 (6 subsets x 1,000) + c40 (5 subsets), download script `_script/download.py` (v4, EU2 server) | form approved by TUM; email has the links | research only, no redistribution |
| `ffpp_benchmark/` 1.1 GB | 1,000 hidden-benchmark PNGs | Alex's browser | benchmark policy: one submission |
| `audioseal/` 89 MB | AudioSeal generator/detector checkpoints | HF `facebook/audioseal` | MIT |
| `raw/`, `clips/`, `cache/` | main project | earlier sessions | see README |

Deletable after a backup (Alex's decision, NOT done): the archives whose contents are extracted: `asvspoof/LA.zip`, `asvspoof/PA.zip`, `celebdf/*.zip`, `dfdc/deepfake-detection-challenge.zip`. Together about 42 GB. `lavdf/LAV-DF.tar` holds train/dev that are NOT extracted; keep it.
Planned: upload archives to a private Google Drive folder (`rclone copy ... gdrive:datasets/deepfake/`, remote `gdrive:` works, 4.7 TiB free) when training is finished. The folder must stay unshared (licences forbid redistribution).

## 4 · Decisions waiting for Alex

1. FF++ hidden benchmark: submit `outputs/dfdc04/ffpp_benchmark_submission.zip` (balanced-accuracy threshold 0.24, 29% of frames called fake)? It goes public under a name; one submission per two weeks.
2. Delete the extracted archives listed above (about 42 GB) after the Drive upload?
3. Deepfake-Eval-2024: manual HF gate, approval pending from the authors (nothing to do unless they email).

## 5 · Queue (Fable's ranked list, `docs/tutorial_ideas_fable_2026-11-21.md`)

Done or under way: V1 (voice 01), I1 (images 01), W1 (voice 03), E1 (industry 01), D2 (rPPG), D4 in part (dfdc 04).
Next, data on disk, no download:
1. D1 laundering video: re-encode / resize / blur clips and re-score every video detector we have.
2. LAV-DF tutorial (lip-sync / audio-visual fakes): metadata already shows a duration leak (AUC 0.632); per-modality table (6,906 real, 6,452 video-only, 6,373 audio-only, 6,369 both).
3. D3 lip-sync mismatch from scratch (mouth opening vs loudness), on LAV-DF.
4. V5 audio laundering (phone codecs, MP3, Opus) on the voice detectors; reuse `pvd/watermark.py` attacks.
5. W2 C2PA content credentials by hand (CPU, seconds).
6. E3 adversarial noise against the DFDC winner and the CLIP probe.
7. I5 generator attribution (reuse the CLIP features).
Need a download (no form): I2/I3 Synthbuster and spectral fingerprints, V2 In-the-Wild + three front ends, V3/V4 TTS zoo and WaveFake, I4, I6, W3, I7.
Blocked: D5 (Deepfake-Eval-2024 gate), D6 (needs CUDA), E2 (needs Alex as the test subject).

## 6 · Rules and gotchas learned today (each cost time once)

* **GIFs on GitHub:** only inline `<img src="data:image/gif;base64,...">` renders in a private repo; `pvd.viz.gif()` does it.
* **transformers 5.x:** `CLIPModel.get_image_features` returns an output object; use `.pooler_output` (= projected embedding, checked).
* **pandas 3.x:** `groupby(...).apply(lambda d: d.sample(...))` drops the grouping columns; use `pd.concat([d.sample(...) for _, d in df.groupby(...)])`.
* **ASVspoof PA FLAC:** libsndfile/libFLAC 1.5 reject 49% of files; ffmpeg decodes them and matches the stored MD5. `pvd.audio.load` falls back to ffmpeg and raises unless the MD5 matches. Failures differ by class (62% of bona fide readable vs 49% of spoofs), so never drop failing files.
* **Pickled checkpoints:** never `torch.load(weights_only=False)` on downloaded weights. DFDC winner: weights-only + allowlist (`pvd.dfdc.load_winner`). AudioSeal: restricted unpickler (`pvd.watermark.safe_load`), with a negative control that refuses `os.system`.
* **Ethics (Alex agreed 2026-11-21):** FF++ may show ONE person with the five fakes (dfdc 04, section 1b). Otherwise no galleries of real people (Vript, Celeb-DF, DFDC beyond consenting actors, UCF victims); show averaged maps and numbers.
* **Examples (Alex 2026-11-21: "pictures are worth a thousand words"):** when a notebook names kinds of things (methods, attacks), show one example of each side by side, with the evidence under it.
* **Downloads:** never delete a downloaded dataset without asking (PA.zip incident). Google Drive large files: browser download, not gdown.
* **GPU:** one heavy MPS job at a time; the peer session (iwb-agent1-03) runs CPU jobs only and agreed to 4 nice'd workers from us.
* **Thresholds:** choosing a benchmark threshold by mean per-class accuracy with 4 fake classes vs 1 real called 99.5% of real videos fake; use balanced real/fake accuracy.

## 7 · Environment

* Repo: `~/PycharmProjects/physics-video-detect`, GitHub `alexchilton/physics-video-detect` (private), branch `main`.
* Python: `.venv` (3.11); extras installed: dfdc (timm), i2v (diffusers, importlib-metadata pinned 9.1.0), voice (soundfile), watermark (audioseal 0.2.1).
* Notebooks are generated: edit `*/notebooks/src/*.py`, then `scripts/build_notebooks.py <nn> --dir <folder>/notebooks --execute` (PVD_QUICK=0 for the full run). Never hand-edit an `.ipynb`.
* Tests: `.venv/bin/python -m pytest -q tests/` (19 passed at the last run).
