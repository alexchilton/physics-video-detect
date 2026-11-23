# Handoff · 2026-11-21 evening (updated 09:08, 2026-11-22)

State of the deepfake tutorial work, written before a planned stop (2026-11-22, 10:00: Microsoft exam, all Claude sessions closed).
Read this first when resuming; then `git log --oneline | head -20`.


## 0 · Pictures pass (Alex 2026-11-22 evening: "a picture is as valuable as a thousand words"; local repo NOT deleted until done)

Rule: every section that names a thing shows it (an example image, clip, spectrogram or diagram), not only a chart. Images go in code-cell OUTPUTS:
a markdown image link renders blank on GitHub in a private repo (that is why industry 01's attack-surface diagram was invisible).
Done 2026-11-22: industry 01 (call flow, 10,000-calls dots + tree, spectrograms, diagram as output), provenance 01 (nine operated pictures framed by the verdict),
av 01 (mouth-box strip + curves + half-speed GIF, real original vs 'both' fake; mouth box only, never the face).
To do (audit 2026-11-22 23:05, picture counts include charts):
- markdown image links (blank): dfdc 04, voice 03.
- thin: attacks 08 (0), attacks 09, dfdc 06, notebooks 06 (1 each); attacks 01/04/06/07/10, images 02/03, voice 02/04/06 (2 each); wild 01 haggis (no GIF of the reel).
- CPU-only first (voice, images, wild, the two link fixes); attacks need MPS (busy with hotosm H33 until ~06:00 on 2026-11-23).
Done 2026-11-23: attacks 08 (BPDA example, eff1fb3), 09 (CIFAR grid + pixel scale, c7290a0), 01 (controls strip, f8016b1), 04 (channel residue, d068f7b). attacks 10 (75712dc). Left: attacks 06 (running), 07; notebooks 06; wild 01 haggis GIF.
Data: all of data/ is on Drive or in git (docs/data_manifest.md). Alex 2026-11-23 00:20: delete AS WE GO, each dataset as soon as its last notebook in this pass is pushed.
Deleted 2026-11-23 00:26 (each matched its Drive copy): lavdf/, in_the_wild/ (features kept, in git), raw/nexar, raw/ucf_crime, wavefake/generated_audio.zip (extracted copy kept for voice 06). Free went 18 -> 101 GiB.
synthbuster.zip was deleted too and restored from Drive (images 03 reads the zip directly; check the NOTEBOOK, not only src/pvd, before deleting).
Delete next, after the notebook named is executed and pushed:
- DONE 00:55: celebdf/ (9.5 GB), after dfdc 04 (30ff38b).
- DONE 00:56: ljspeech/, wavefake/generated_audio/ (7.4 GB), after voice 06 (2f208a5).
- DONE 05:07: asvspoof/ LA+PA audio (24 GB), after voice 02 (9867f2e); voice 04 already had its channel spectrograms, attacks 03 reads no audio. asvspoof/features kept.
- DONE 05:07: synthbuster.zip (12.4 GB): images 03 already shows one example per generator, no rerun needed.
- genimage/: after images 02, 03 and attacks 01, 02, 05, 06.
- DONE 14:08: ffpp/, dfdc/ (crops, models, unpacked x; the zip is on Drive), cifar10/, weights/ (26 GB), after attacks 10 (75712dc); each rclone check 0 differences (logs/predelete_check.log). Free 84 -> 110 GiB.
- DONE 17:03: genimage/ (10 GB; 58,333 files), after attacks 06 (6e7a0c3), the last of 01/02/03/05/06 that read it. Drive held only the two source archives, so the unpacked folder went up as one tar: _derived/genimage_unpacked.tar, md5 bf2bd46d98234c7fbebe69d58154c4c3 local = remote, 11,118,151,680 bytes (logs/genimage_tar.log). Free 138 GiB.
- raw/physics_iq, clips/: after attacks 07, 08.
- Last: the whole local repo, once git status is clean and pushed. cache -> _derived/cache: DONE 10:27, rclone check 0 differences, 40,251 matching files.

## 1 · What is finished and pushed

| folder | notebooks | headline |
|---|---|---|
| `notebooks/` (main project) | 00-05 | V-JEPA probe catches unseen Sora/Kling (AUC 0.88-0.97); flow physics does not generalise; README "Findings" |
| `dfdc/` | 01-06 | DFDC winner catches identity swaps (FF++ 0.94-0.97, Celeb-DF 0.96), not re-enactment (0.54-0.57) or generated people (Sora 0.47); 04 has one FF++ person with five fakes |
| `voice/` | 01-06 | leading silence alone EER 16.1% vs LFCC 17.1% (LA); PA: shortcut gone, LA->PA transfer AUC 0.46; FLAC decode fix; In-the-Wild: silence reverses, LA-trained LFCC EER 0.575; WaveFake: unseen vocoder 0.005-0.065 in-domain |
| `images/` | 01-03 | "PNG or not" AUC 1.000 on GenImage; size leak 0.737 on "Unbiased"; CLIP probe 0.926 equalised; Synthbuster: CLIP probe flags 63.5% of real video frames (content shift), Wang catches 0.2-15% |
| `av/` | 01 | LAV-DF: duration shortcut AUC 0.632; lip sync r=0.17 on reals; 'both' fakes too well synced (0.60 vs 0.14), video-only drops (-0.13) |
| `attacks/` | 01-10 | PGD at 1 grey level flips 100% of B7 fakes (34 crops); EOT survives H.264; V-JEPA fooled at eps 2, physics via BPDA at eps 4, neither transfers to the other; ensemble/sibling transfer; one pixel fails at 380 px |
| `provenance/` | 01 | C2PA by hand: bit flip / comment / transplant = Invalid; re-save, screenshot, strip = no credential; signed crop keeps history |
| `industry/` | 01 | base rates; voice LFCC catches 29% at 0.01% FPR; ~30,000 clean reals needed to claim 0.01%; cost model vs call-back |

Each folder's README has the measured results. The main README has a table of all folders.

## 2 · In progress at the stop

| item | state | how to resume |
|---|---|---|
| voice 03 AudioSeal attack lab | DONE and pushed 2026-11-21 (commit d411a07) | - |
| D2 rPPG "does a deepfake have a pulse?" (dfdc 05) | DONE and pushed 2026-11-21: real FF++ faces show no pulse (face SNR = wall SNR), so no-pulse AUC 0.47-0.50; Deepfakes 0.405 (fakes more periodic); written-in 0.5 grey pulse survives CRF 23 | open: Deepfakes flicker spectrum (HYPOTHESIS), raw FF++, CHROM |
| SVD matched-fakes pilot + notebook 06 | DONE 2026-11-21: 12/12 clips, manifest rebuilt (backup scratch/manifest_before_svd.csv). Raw pairs: format-only 12/12. Real takes re-encoded to SVD format (data/clips/svd_format/): format-only 8/12 (AUC 0.54); V-JEPA 11/12 (0.898), flow physics 11/12 (0.871) | next: an unseen I2V model on the same 12 frames (needs MPS, ~20 min/clip for SVD-size models; tell iwb-agent1-03 first). NOTE: notebooks 00-05 now see 12 extra fakes in the manifest if re-run; their README numbers are from the 625-clip manifest |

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
Drive (2026-11-21 evening): LA.zip, Celeb-DF v1/v2 zips, DFDC zip, benchmark zip uploaded, hash-checked and DELETED locally (Alex's yes). Group C: GenImage tiny + unbiased zips and raw/genvidbench/GenVidBench uploaded, rclone check 0 differences (1/1, 1/1, 8/8), DELETED 20:50 (106 GiB free after). raw/vript/vript uploaded, rclone check 4645/4645 matching, 0 differences, DELETED locally 23:30 (the 140 normalised clips in data/clips/vript stay; a manifest rebuild needs the raw files back from Drive). FF++ manipulated_sequences also on Drive (9000/9000 matching) but KEPT locally: still used by dfdc/ and attacks/. PA.zip uploaded (1/1 matching, 0 differences) and DELETED locally 00:15; the extracted data/asvspoof/PA stays. LAV-DF.tar uploaded (1/1, 0 differences) and KEPT locally (Alex). All uploads finished 00:14. Earlier plan: upload archives to a private Google Drive folder (`rclone copy ... gdrive:datasets/deepfake/`, remote `gdrive:` works, 4.7 TiB free) when training is finished. The folder must stay unshared (licences forbid redistribution).

## 4 · Decisions waiting for Alex

1. FF++ hidden benchmark: submit `outputs/dfdc04/ffpp_benchmark_submission.zip` (balanced-accuracy threshold 0.24, 29% of frames called fake)? It goes public under a name; one submission per two weeks.
2. Delete the extracted archives listed above (about 42 GB) after the Drive upload?
3. Deepfake-Eval-2024: manual HF gate, approval pending from the authors (nothing to do unless they email).

## 5 · Queue (Fable's ranked list, `docs/tutorial_ideas_fable_2026-11-21.md`)

Done or under way: V1 (voice 01), I1 (images 01), W1 (voice 03), E1 (industry 01), D2 (rPPG), D4 in part (dfdc 04).
Next, data on disk, no download:
1. DONE: D1 laundering (dfdc 06): AUC survives ordinary re-uploads, the 0.5 threshold does not (messenger: 90% -> 75-78% caught; CRF 40: 50-65%); blur raises real false alarms to 32.5%.
2. DONE: LAV-DF tutorial + D3 lip-sync from scratch (av/ 01). Open: proper lip landmarks (mediapipe, not installed: ask), SyncNet.
4. DONE: V5 audio laundering (voice 04): MP3 64 saturates LFCC (all scores 1.0), phone EER 0.546; Opus/EnCodec keep ranking but flag 97-100% of reals; padding fakes kills silence detector.
5. DONE: W2 C2PA (provenance 01). c2pa-python 0.39 + cryptography installed as extra `provenance`; test files in data/c2pa_testfiles.
6. DONE: E3 adversarial noise (attacks 01), full run.
8. DONE: attacks 02, reproduction of Carlini & Farid 2020 (L0 curve matches; all-pixel AUC 0.033; Wang's twin checkpoint transfers, own surrogate does not) against Wang et al.'s ResNet-50 (weights in data/weights/cnndetection, weights_only=True loads). Clean AUC on Tiny GenImage BigGAN 0.969 (paper 0.966 on ProGAN); diffusion: GLIDE 0.80, ADM 0.66, SD 1.5 0.60.
9. DONE: attacks 03, targeted attack demo (B/32 transfer 0.0%, JPEG q90 undoes it): a hand-drawn cartoon mouse -> CLIP zero-shot "Barack Obama" (scratch/mouse_to_obama.py: eps 1 gives 98.9%). No photo of a real person used or shown. Transfer to a second CLIP (ViT-B/32) needs Alex's OK for the download.
10. DONE: attacks 04, survive the upload (EOT through JPEG, tested on H.264): eps 2 plain 8% after CRF 23, EOT 47%; eps 8 EOT 100% / 91% (CRF 23 / 28).
11. DONE: attacks 05 Goodfellow FGSM + linear explanation (FGSM eps 1: 0.92 -> 0.24-0.54; linear CIFAR: eps to flip 20.6 -> 3.0 grey levels from 192 to 49,152 inputs). CIFAR-10 binary downloaded to data/cifar10 (Alex OK).
11b. DONE: wild/01_haggis (Facebook reel, small file in git under data/wild/): probe B flags 20-25 s (96th pct of reals, 10% FPR only). CORRECTION: the whisky label is a stable parody brand ('JAEN BAERY'), it does NOT change frame to frame (my first low-res reading was wrong).
12a. DONE 02:50: attacks 07 full (8 SVD fakes): PGD eps 2 through V-JEPA flags 8/8 -> 0/8 (random noise 7/8); flow physics 6/8 -> 5/8 (eps 2), 8/8 (eps 8): no transfer.
12b. DONE 03:15: attacks 08 full (12 SVD fakes): BPDA on flow physics flags 9/12 -> 2/12 at eps 4 (random 10/12); V-JEPA still 12/12, its P(fake) rises 0.029 -> 0.598 at eps 32. Next test proposed, not run: joint attack on both.
12c. DONE 04:08: attacks 09 full: one-pixel on own CIFAR CNN (0.899) 25.5/59.0/63.0% at 1/3/5 px (random 15.0/26.0/30.5%); B7 face crops 0/12.
12d. DONE 07:02 (ran 04:08-07:02): attacks 06 full: joint held-out CNN top-1 0.505-0.586 at eps 8 (single 0.687-0.798), ViT 0.828; targeted transfer 0/99. Was: attacks 06 full (120 images), logs/attacks06_full.log, ESTIMATE done ~07:00; its notebook and src are untracked until then (quick-run notebook on disk). Downloading In-the-Wild audio (8.16 GB, public, no form) to data/in_the_wild/, logs/dl_in_the_wild.log; not yet used by any notebook.
12e. DONE: voice 05 In-the-Wild (downloaded, unzipped in data/in_the_wild, features cached in data/in_the_wild/features): silence shortcut reverses; LA-trained LFCC EER 0.171 -> 0.575 in the wild; trained in the wild 0.072. Zip kept (8.16 GB) until Alex decides.
12f. DONE: voice 06 WaveFake (zip 28.92 GB + LJSpeech 2.75 GB downloaded, kept; 2,000-sentence subset extracted): silence at chance; LA-trained LFCC 0.30-0.49; trained on WaveFake, unseen vocoder 0.005-0.065. Disk free 72 GiB after it.
12g. DONE 07:18: images 03 Synthbuster: CLIP probe 64-95% caught at 5% FA BUT flags 63.5% of real video frames (content shift, not detection); Wang flags 2.3% of real frames, catches 0.2-15% (SD2 40.6%). Needs RAISE-1k reals (form: Alex's decision). Was: images 03 Synthbuster (zip 12.37 GB in data/synthbuster, CC BY-NC-SA, read from the zip, not extracted; src images/notebooks/src/03_synthbuster.py written, not run): CLIP probe + Wang ResNet-50 per generator at 5%/1% false alarms set on held-out GenImage reals (RAISE reals need a form: not used). Runs after attacks 06 full. LTX-Video (matched fakes part 2) NOT started: weights ~15 GB+ (ESTIMATE) and ~20 min/clip on MPS do not fit before 10:00.
12h. DONE 07:39: attacks 10: eps 1 made on seed 111 hides 77% of fakes from seed 555 and fools their average on 90%; made on both 100%. Was: attacks 10 sibling checkpoint (DFDC winner seed 111 vs seed 555, downloaded 267 MB to data/dfdc/models/final_555_b7; pvd.dfdc.load_winner(seed=)), logs/attacks10_full.log, ESTIMATE done ~08:30. If the session ended first: rerun `PVD_QUICK=0 PYTHONPATH=src .venv/bin/python scripts/build_notebooks.py 10 --dir attacks/notebooks --execute`, then write lessons; src and dfdc.py change are committed.
12i. REVIEW 2026-11-22 (Fable, docs/review_fable_2026-11-22.md: 3 high, 9 medium, 9 low). TEXT FIXED and pushed: H2, H3, M1, M2, M3, M5, M6, M7, M8, M9, L1, L2, L3, L4, L5, L6, L8, L9 (and M4 described as unequal effort).
    STILL OPEN (all need compute; MPS is the peer's from ~09:00):
    a. DONE 2026-11-22 12:40: H1 attacks 08 fixed (empty-mask frames dropped in stand_in_features, finite-gradient assert) and rerun full: BPDA flags 0/12 at eps 4/8/16/32 (was 2/12), V-JEPA still 12/12 (median 0.029 -> 0.932 at eps 32); lesson 3, attacks/README and docs/overview rewritten.
    b. H2 images 03: add a still-photo real control from a non-ImageNet source (not video frames), a Wang arm on a 256 px crop without resizing, and ideally the matched RAISE-1k reals (registration form: Alex's decision). Then decide whether "not an ImageNet photo" holds.
    c. DONE 2026-11-22 ~14:35: M4 attacks 09 equal-effort random control (40,400 random candidates per image, best kept), full rerun (logs/attacks09_m4.log, EXIT 0): random 23.0 / 39.5 / 49.0% at 1/3/5 px vs evolution 25.5 / 58.5 / 63.5%; lesson 2 rewritten (most of the one-pixel rate is budget, not search). Lesson text copied into the executed notebook from a no-execute build (markdown cells only; code cells checked identical).
    d. DONE 2026-11-22 13:15: L7 attacks 09 fixed (a last-generation success counts) and rerun full: 25.5 / 58.5 / 63.0% at 1/3/5 px (was 25.5 / 59.0 / 63.0): no measurable change; the one-image drop at 3 px is MPS noise, the fix can only add successes.
    e. attacks 05 was not in the review's scope: review it.
    f. Other open points from the review not yet acted on: attacks 09 B7 crops come from at most 6 videos with a 1,260-evaluation search (lesson 4 says so); attacks 07/08 thresholds rest on 22 real takes (now stated, not fixed: a larger real set would fix it).
12j. Drive 2026-11-22 (gdrive:datasets/deepfake/, private): in_the_wild zip, ljspeech tar, dfdc_winner/final_555_b7, synthbuster zip each 1 matching, 0 differences; in_the_wild zip and LJSpeech tar DELETED locally 08:50 (Alex's yes; extracted files stay). WaveFake zip upload started 08:43; delete it locally only after its rclone check shows 0 differences (Alex said yes). Synthbuster zip and final_555_b7 KEPT locally (read by images 03 / attacks 10). The peer session iwb-agent1-03 has MPS from ~09:00 (Vessel CNN, 2-4 h).
12. IN PROGRESS (Alex 00:00: "yes to 7,8,9 and anything else possible"): attacks 06 ensemble transfer (Liu 2017, running), 07 PGD through V-JEPA + physics transfer, 08 BPDA on flow physics (Athalye 2018), 09 one-pixel (Su 2019, CIFAR + B7). Sources written in attacks/notebooks/src; 07-09 not yet run. After them: haggis demo notebook, B7 second seed checkpoint, then public no-form downloads one at a time (In-the-Wild, WaveFake, Synthbuster, LTX-Video), size stated first.
13. Paper-reproduction series (Alex 2026-11-21 "sure"): order Carlini & Farid (02), Hussain 2021 + Athalye EOT (survive JPEG/H.264), Goodfellow FGSM, Liu 2017 ensemble transfer, Athalye BPDA on flow physics, Su one-pixel. Downloads for these: timm ImageNet models, CIFAR-10, RAFT.
7. DONE: I5 attribution (images 02): 76.3% closed set; unseen generator flagged unknown 7-19%.
Need a download (no form): I2/I3 Synthbuster and spectral fingerprints, V2 In-the-Wild + three front ends, V3/V4 TTS zoo and WaveFake, I4, I6, W3, I7.
Blocked: D5 (Deepfake-Eval-2024 gate), D6 (needs CUDA: Alex 2026-11-21, low priority, negotiate the box with "Claude 1" later, not soon), E2 (needs Alex as the test subject).

## 6 · Rules and gotchas learned today (each cost time once)

* **GIFs on GitHub:** only inline `<img src="data:image/gif;base64,...">` renders in a private repo; `pvd.viz.gif()` does it.
* **transformers 5.x:** `CLIPModel.get_image_features` returns an output object; use `.pooler_output` (= projected embedding, checked).
* **pandas 3.x:** `groupby(...).apply(lambda d: d.sample(...))` drops the grouping columns; use `pd.concat([d.sample(...) for _, d in df.groupby(...)])`.
* **ASVspoof PA FLAC:** libsndfile/libFLAC 1.5 reject 49% of files; ffmpeg decodes them and matches the stored MD5. `pvd.audio.load` falls back to ffmpeg and raises unless the MD5 matches. Failures differ by class (62% of bona fide readable vs 49% of spoofs), so never drop failing files.
* **Pickled checkpoints:** never `torch.load(weights_only=False)` on downloaded weights. DFDC winner: weights-only + allowlist (`pvd.dfdc.load_winner`). AudioSeal: restricted unpickler (`pvd.watermark.safe_load`), with a negative control that refuses `os.system`.
* **Ethics (Alex agreed 2026-11-21):** FF++ may show ONE person with the five fakes (dfdc 04, section 1b). Otherwise no galleries of real people (Vript, Celeb-DF, DFDC beyond consenting actors, UCF victims); show averaged maps and numbers.
* **Examples (Alex 2026-11-21: "pictures are worth a thousand words"):** when a notebook names kinds of things (methods, attacks), show one example of each side by side, with the evidence under it.
* **Downloads:** never delete a downloaded dataset without asking (PA.zip incident). Google Drive large files: browser download, not gdown.
* **Notebook builds keep outputs:** `scripts/build_notebooks.py` without `--execute` keeps the stored outputs of code cells whose code is unchanged, so lessons can be written after a long run without re-running it.
* **GPU:** one heavy MPS job at a time; the peer session (iwb-agent1-03) runs CPU jobs only and agreed to 4 nice'd workers from us.
* **Thresholds:** choosing a benchmark threshold by mean per-class accuracy with 4 fake classes vs 1 real called 99.5% of real videos fake; use balanced real/fake accuracy.

## 7 · Environment

* Repo: `~/PycharmProjects/physics-video-detect`, GitHub `alexchilton/physics-video-detect` (private), branch `main`.
* Python: `.venv` (3.11); extras installed: dfdc (timm), i2v (diffusers, importlib-metadata pinned 9.1.0), voice (soundfile), watermark (audioseal 0.2.1).
* Notebooks are generated: edit `*/notebooks/src/*.py`, then `scripts/build_notebooks.py <nn> --dir <folder>/notebooks --execute` (PVD_QUICK=0 for the full run). Never hand-edit an `.ipynb`.
* Tests: `.venv/bin/python -m pytest -q tests/` (19 passed at the last run).
