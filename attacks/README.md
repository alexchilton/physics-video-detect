# Attacks: changing a few pixels to fool a detector

A detector is a function with a gradient.
Anyone who has the model can ask which tiny change to the pixels lowers the fake score most, and apply it.
These notebooks measure how small that change can be for the detectors in this repository, what an ordinary re-save does to it, and how the classic papers' numbers hold up.

## Notebooks

| notebook | what it shows | runs on |
|---|---|---|
| [`01_adversarial_noise`](notebooks/01_adversarial_noise.ipynb) | PGD (L∞) against the DFDC winner (EfficientNet-B7, FF++ face crops) and the CLIP probe (GenImage); controls: random noise of the same size, PNG, JPEG q90 | MPS, about 50 min (full) |
| [`02_carlini_farid`](notebooks/02_carlini_farid.ipynb) | reproduction of Carlini & Farid (CVPRW 2020) against Wang et al.'s ResNet-50 on BigGAN: lowest-bit flips (L0 and all-pixel), a universal 24 × 24 patch, black box via a home-made surrogate and via Wang's second checkpoint; a resize confound | MPS, about 25 min (full) |

## Measured in notebook 01 (full run, 2026-11-21)

* **One grey level is enough.** At ε = 1 of 255 (PSNR 51 dB), PGD made 100% of the attacked B7 fakes (34 crops) score "real" and 95% of the reals (42) score "fake". The CLIP probe flipped 100% both ways already at ε = 0.5.
* **The direction matters, not the size.** Random ±1 noise flipped 0% of the B7 fakes; on the CLIP probe it flipped 12%, so that probe's margin is thin to begin with.
* **JPEG q90 undoes part of a 1-grey-level attack, not a 2-level one.** B7: 65% of the flips survive at ε = 1, 91% at ε = 2. CLIP probe: 77% and 98%.
* **White box only.** The attacker had the weights. Transfer to an unseen detector and survival through H.264 are not measured in notebook 01.

## Measured in notebook 02 (full run, 2026-11-21; 200 BigGAN fakes + 200 reals, same resize for both)

* **The paper's headline reproduces.** Flipping the lowest bit of 1 / 2 / 4 / 11% of the pixel values hides 43.6 / 73.0 / 93.9 / 99.4% of the fakes (paper, on ProGAN: 50 / 71.3 / 89.7 / ~100%). Every value allowed: AUC 0.962 to 0.033 (paper 0.0005).
* **A home-made surrogate transfers nothing; the detector's own second checkpoint transfers almost everything.** PGD on our ResNet-18 (AUC 0.80) leaves Wang's detector at 0.995; PGD on Wang's `blur_jpg_prob0.1` takes it to 0.341 at 1 grey level and 0.004 at 8.
* **Our universal patch is weaker than the paper's** (AUC 0.467 vs 0.085; a random patch 0.929).
* **A resize confound:** straight to 224 px, BigGAN fakes are upscaled (blurry) and reals downscaled (sharp). Our surrogate learned the blur (0.977); Wang's detector did not depend on it (0.963 vs 0.948). The notebook resizes both through 128 px.
* **JPEG q90 after the attack:** AUC back to 0.291 (q75: 0.604).
* **The 2020 GAN detector misses diffusion images:** GLIDE 0.577, ADM 0.653, SD 1.5 0.545.

## Data and terms

FF++ (Deepfakes c23 and originals) and Tiny GenImage, as in `dfdc/` and `images/`. No face crop is displayed; only a generated GenImage picture is shown.
DFDC winner weights: Selim Seferbekov's released checkpoint (seed 111), loaded with `torch.load(weights_only=True)` and an allow-list.
Wang et al. (CNNDetection) weights: `blur_jpg_prob0.5.pth` and `blur_jpg_prob0.1.pth` from the authors' links, in `data/weights/cnndetection/`; they hold only tensors, an optimiser state and a step count, and load with `weights_only=True`.

## Running it

```bash
python scripts/build_notebooks.py 01 --dir attacks/notebooks --execute           # quick: 6 videos, 40 images
PVD_QUICK=0 python scripts/build_notebooks.py 01 --dir attacks/notebooks --execute
```
