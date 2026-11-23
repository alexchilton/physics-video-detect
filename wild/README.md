# Wild: single clips from the internet

Clips someone sends with the question "is this fake?", run through the repository's detectors one at a time.
Each clip is a small file kept in git under `data/wild/`; notebooks show small frames only, and no faces.

## Notebooks

| notebook | what it shows | runs on |
|---|---|---|
| [`01_haggis`](notebooks/01_haggis.ipynb) | a 25 s Facebook reel ("Tracking The White Tash Haggis"): five windows scored by the V-JEPA probe of notebooks 04-06, and the whisky label frame by frame | CPU, seconds (V-JEPA features cached) |

## Measured in notebook 01 (2026-11-22; one reel, an example, not a rate)

* **0-20 s look real to the detector** (probe with Sora/Kling: 32nd-81st percentile of real clips, nothing flagged).
* **20-25 s, the creature taking the bottle, is flagged** at a 10% false-alarm rate (P(fake) 0.78, 96th percentile of real clips), not at 1%.
* **The label is a stable parody brand**, not text that changes from frame to frame (checked at full resolution after a low-resolution first look suggested otherwise).
* **Verdict:** real footage, then either a puppet or an AI continuation; not conclusive; the one flagged window (20-25 s, at 10% false alarms) is weak evidence: one flag in five windows happens about 41% of the time by chance (ESTIMATE, windows assumed independent).

## Running it

```bash
yt-dlp -o "data/wild/fb_reel_2070678676963470/reel.%(ext)s" --write-info-json "https://www.facebook.com/reel/2070678676963470"
python scripts/build_notebooks.py 01 --dir wild/notebooks --execute
```
