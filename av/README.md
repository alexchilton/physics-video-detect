# Audio-visual deepfakes: a few words changed

The most damaging fake is often not a new face but a real person saying one word they never said.
LAV-DF (Cai et al., DICTA 2022) builds exactly that from VoxCeleb2 talking heads: a few words of the transcript are swapped for words that flip the meaning, and the audio, the mouth, or both are replaced only for those words.

## Notebooks

| notebook | what it shows | runs on |
|---|---|---|
| [`01_lavdf`](notebooks/01_lavdf.ipynb) | the four classes and where the fake part sits in time; what the file length and bitrate give away; lip-sync from scratch (mouth vs loudness) with positive and negative controls; how each class breaks sync; localisation and clip-level detection | CPU, about 40 min (cached after the first run) |

## Measured in notebook 01 (LAV-DF test split, 2026-11-21)

* **The file length is a shortcut.** Duration alone separates fakes from reals with AUC 0.632 (all 26,100 test clips); with duration matched exactly, bitrate still gives 0.601.
* **Lip sync from scratch passes its controls, weakly:** mouth motion follows loudness with r = 0.17 at 40 ms on real clips; with another clip's audio, |r| ≤ 0.02.
* **Each fake class breaks sync differently (500 clips each):** "both" is *too well* synced inside the fake words (0.60 vs 0.14 outside); "video-only" loses sync (−0.13 vs 0.14); "audio-only" barely changes (0.08 vs 0.13).
* **So a one-sided detector misses half the fakes:** "low sync = fake" localises video-only segments (AUC 0.665) and points away from "both" (0.321); a two-sided score reverses that. Clip-level AUC from sync alone is 0.58-0.59, below the file-length shortcut.

## Data and terms

LAV-DF: gated on Hugging Face (`ControlNet/LAV-DF`), non-commercial research, VoxCeleb2 terms. It shows real people, so no face is displayed in the notebook; only signals and numbers.
Only the test split is extracted (`data/lavdf/LAV-DF/test`, 26,100 clips); train and dev stay in `LAV-DF.tar`.

## Running it

```bash
python scripts/build_notebooks.py 01 --dir av/notebooks --execute          # quick: 40 clips per class
PVD_QUICK=0 python scripts/build_notebooks.py 01 --dir av/notebooks --execute
```
