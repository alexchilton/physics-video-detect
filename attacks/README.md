# Attacks: changing a few pixels to fool a detector

A detector is a function with a gradient.
Anyone who has the model can ask which tiny change to the pixels lowers the fake score most, and apply it.
These notebooks measure how small that change can be for the detectors in this repository, what an ordinary re-save does to it, and how the classic papers' numbers hold up.

## Notebooks

| notebook | what it shows | runs on |
|---|---|---|
| [`01_adversarial_noise`](notebooks/01_adversarial_noise.ipynb) | PGD (L∞) against the DFDC winner (EfficientNet-B7, FF++ face crops) and the CLIP probe (GenImage); controls: random noise of the same size, PNG, JPEG q90 | MPS, about 50 min (full) |

## Measured in notebook 01 (full run, 2026-11-21)

* **One grey level is enough.** At ε = 1 of 255 (PSNR 51 dB), PGD made 100% of the attacked B7 fakes (34 crops) score "real" and 95% of the reals (42) score "fake". The CLIP probe flipped 100% both ways already at ε = 0.5.
* **The direction matters, not the size.** Random ±1 noise flipped 0% of the B7 fakes; on the CLIP probe it flipped 12%, so that probe's margin is thin to begin with.
* **JPEG q90 undoes part of a 1-grey-level attack, not a 2-level one.** B7: 65% of the flips survive at ε = 1, 91% at ε = 2. CLIP probe: 77% and 98%.
* **White box only.** The attacker had the weights. Transfer to an unseen detector and survival through H.264 are not measured in notebook 01.

## Data and terms

FF++ (Deepfakes c23 and originals) and Tiny GenImage, as in `dfdc/` and `images/`. No face crop is displayed; only a generated GenImage picture is shown.
DFDC winner weights: Selim Seferbekov's released checkpoint (seed 111), loaded with `torch.load(weights_only=True)` and an allow-list.

## Running it

```bash
python scripts/build_notebooks.py 01 --dir attacks/notebooks --execute           # quick: 6 videos, 40 images
PVD_QUICK=0 python scripts/build_notebooks.py 01 --dir attacks/notebooks --execute
```
