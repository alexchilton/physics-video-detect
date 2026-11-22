# Attacks: changing a few pixels to fool a detector

A detector is a function with a gradient.
Anyone who has the model can ask which tiny change to the pixels lowers the fake score most, and apply it.
These notebooks measure how small that change can be for the detectors in this repository, what an ordinary re-save does to it, and how the classic papers' numbers hold up.

## Notebooks

| notebook | what it shows | runs on |
|---|---|---|
| [`01_adversarial_noise`](notebooks/01_adversarial_noise.ipynb) | PGD (L∞) against the DFDC winner (EfficientNet-B7, FF++ face crops) and the CLIP probe (GenImage); controls: random noise of the same size, PNG, JPEG q90 | MPS, about 50 min (full) |
| [`02_carlini_farid`](notebooks/02_carlini_farid.ipynb) | reproduction of Carlini & Farid (CVPRW 2020) against Wang et al.'s ResNet-50 on BigGAN: lowest-bit flips (L0 and all-pixel), a universal 24 × 24 patch, black box via a home-made surrogate and via Wang's second checkpoint; a resize confound | MPS, about 25 min (full) |
| [`03_mouse_to_obama`](notebooks/03_mouse_to_obama.ipynb) | a targeted attack as a demo: a hand-drawn cartoon mouse that CLIP zero-shot calls "Barack Obama"; random noise, JPEG, another target, a second CLIP model | MPS, about 3 min |
| [`04_survive_upload`](notebooks/04_survive_upload.ipynb) | does the change survive an upload? Plain PGD vs EOT through random JPEG (Athalye 2018, BPDA gradient; Hussain 2021), tested on JPEG and on H.264 CRF 23/28, which the attack never saw | MPS, about 25 min (full) |
| [`05_fgsm_linear`](notebooks/05_fgsm_linear.ipynb) | reproduction of Goodfellow et al. (ICLR 2015): FGSM on four ImageNet models (ResNet-50, ConvNeXt-T, EfficientNet-B0, ViT-B/16), transfer, how linear the networks are locally, and the dimension argument tested exactly on a linear model (CIFAR-10) | MPS, about 15 min (full) |
| [`06_ensemble_transfer`](notebooks/06_ensemble_transfer.ipynb) | reproduction of Liu et al. (ICLR 2017): single, stacked and joint (ensemble) PGD on three of four ImageNet models, judged on the fourth; untargeted and targeted | MPS, about 3 h (full) |
| [`07_attack_world_model`](notebooks/07_attack_world_model.ipynb) | PGD through the V-JEPA 2 ViT-g encoder and its linear probe (SVD matched fakes); does the change transfer to the flow-physics detector? Controls: random noise, cached vs recomputed scores | MPS, about 70 min (full, 8 clips × 2 budgets) |
| [`08_bpda_physics`](notebooks/08_bpda_physics.ipynb) | BPDA (Athalye et al. 2018) against the flow-physics detector, which has no gradient: a differentiable stand-in for RAFT, the motion mask and the 12 statistics; transfer to V-JEPA | MPS, about 22 min (full) |
| [`09_one_pixel`](notebooks/09_one_pixel.ipynb) | reproduction of Su et al. (2019): differential evolution changes 1, 3 or 5 pixels of CIFAR-10 images (small CNN trained here); random-pixel control; the same attack on the DFDC winner's face crops | MPS, about 50 min (full) |
| [`10_sibling_checkpoint`](notebooks/10_sibling_checkpoint.ipynb) | PGD made on one DFDC winner checkpoint (seed 111), judged by a sibling (seed 555) and by their average; and made on both | MPS, about 20 min (full) |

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

## Measured in notebook 03 (2026-11-21; one drawing, a demonstration, not a rate)

* **One grey level makes a cartoon mouse "Barack Obama" for CLIP ViT-L/14:** P(Obama) 0.0% to 95.5% at ε = 1 (PSNR 52 dB); "a banana" needs ε = 4 for 99.9%.
* **Random noise of the same size does nothing; one JPEG q90 re-save undoes the attack even at ε = 8.**
* **CLIP ViT-B/32, which the attack never saw, says "Mickey Mouse" at every ε (P(Obama) 0.0%).**
* No photo of any person is used or shown: "Barack Obama" is only a sentence CLIP compares the drawing with. The mouse is drawn from circles in the notebook.

## Measured in notebook 04 (full run, 2026-11-21; 6 FF++ Deepfakes videos, 16 consecutive frames each)

* **H.264 erases a small attack:** at ε = 2, plain PGD fools the winner on 97% of frames as a lossless file, on 8% after H.264 CRF 23.
* **Attacking through random JPEG re-saves (EOT) partly carries over to H.264:** 47% at ε = 2, 79% at ε = 4 after CRF 23.
* **At ε = 8 the EOT attack survives a normal upload:** 100% of frames scored real after CRF 23, 91% after CRF 28 (PSNR about 34 dB, ESTIMATE).
* **Random noise of the same size fools nothing**; the codec alone leaves clean fakes at P(fake) 0.99.

## Measured in notebook 05 (full run, 2026-11-21; 500 ImageNet photos, 4 timm models; CIFAR-10 for the linear test)

* **One FGSM step at 1 grey level** drops top-1 accuracy from 0.90-0.94 to 0.24-0.54; random ±1 noise changes nothing. A fire salamander (97%) becomes a common newt (92%) at ε = 2.
* **Transfer is partial:** an ε = 4 image made on one model leaves the others at 0.69-0.88.
* **"Too linear" holds for the ViT (real loss rise 0.2-0.7 of the linear prediction), not for ResNet-50 (12-34 times):** an over-confident model has a near-zero gradient that hides its slope.
* **The dimension argument, exactly:** on a linear pixel model, the ε that flips the median image falls from 20.6 grey levels (192 inputs) to 3.0 (49,152 inputs, upscaled, no new information) at the same accuracy.

## Measured in notebook 06 (full run, 2026-11-22; 99 ImageNet photos all four models get right, one seed)

* **Held-out top-1 at ε = 8:** joint 0.505-0.586 for the CNNs (stacked 0.636-0.717, best single 0.687-0.798); ViT-B/16 0.828 joint.
* **Targeted transfer:** 0 of 99 on every held-out model (one photo, 0.01, in one setting), while the attacked models hit the target 75-100%.

## Measured in notebook 07 (full run, 2026-11-22; 8 SVD fakes from held-out scenes; a demonstration, not a rate)

* **PGD at ε = 2 through V-JEPA:** the probe flags 0 of 8 fakes, from 8 of 8 clean (threshold: 90th percentile of held-out real takes). Random ±2 noise: 7 of 8 still flagged.
* **No transfer to flow physics:** 6 of 8 flagged clean, 5 of 8 after ε = 2, 8 of 8 after ε = 8; at ε = 8 the physics median rises (0.447 -> 0.518), but random ±2 noise raises it as much (0.516).

## Measured in notebook 08 (full run, 2026-11-22; 12 SVD fakes from held-out scenes; a demonstration, not a rate)

* **BPDA at ε = 4 on flow physics:** 9 of 12 fakes flagged clean, 0 of 12 after the attack, and 0 of 12 at every budget up to ε = 32 (random ±4 noise: 10 of 12). The first run left 2 of 12 flagged because a NaN gradient on empty-mask frames kept the attack off those two clips; fixed and rerun 2026-11-22 (notebook lesson 3).
* **No transfer to V-JEPA:** 12 of 12 still flagged at every budget; its median P(fake) rises from 0.029 to 0.932 at ε = 32 (rerun 2026-11-22 after the stand-in fix).

## Measured in notebook 09 (full run, 2026-11-22; 200 CIFAR-10 test images, one seed; 12 FF++ fake crops)

* **CIFAR-10 (own CNN, test accuracy 0.899):** 1 / 3 / 5 pixels fool it on 25.5 / 58.5 / 63.5% of images (third full run 2026-11-22; earlier runs 59.0 / 63.0 at 3 / 5, MPS noise) (paper: about 70% for one pixel on its networks).
* **Random search at the same cost (40,400 candidates, review M4):** 23.0 / 39.5 / 49.0% (best of 400: 15.0 / 26.0 / 30.5%). At 1 pixel the evolution is barely ahead of random; at 3 and 5 pixels by 19 and 14.5 points.
* **DFDC winner on 380 × 380 crops:** 0 of 12 fooled at 1 and 5 pixels (smaller search: population 60, 20 generations).

## Measured in notebook 10 (full run, 2026-11-22; 70 FF++ crops both seeds get right)

* **Made on seed 111, ε = 1:** seed 555 misses 77% of fakes and flags 69% of reals; the average of both seeds is fooled on 90% / 92%. Random noise: 0% / 3%.
* **Made on both, ε = 1:** 100% / 100% on the average.

## Data and terms

ImageNet models: timm `resnet50.a1_in1k`, `convnext_tiny.fb_in1k`, `efficientnet_b0.ra_in1k`, `vit_base_patch16_224.augreg2_in21k_ft_in1k` (safetensors). CIFAR-10: the binary release (`cifar-10-binary.tar.gz`, MD5 c32a1d4ab5d03f1284b67883e8d87530) in `data/cifar10/`, read with numpy, no pickle.

FF++ (Deepfakes c23 and originals) and Tiny GenImage, as in `dfdc/` and `images/`. No face crop is displayed; only a generated GenImage picture is shown.
DFDC winner weights: Selim Seferbekov's released checkpoints, seed 111 (attacks 01, 09, 10) and seed 555 (attacks 10), loaded with `torch.load(weights_only=True)` and an allow-list.
Wang et al. (CNNDetection) weights: `blur_jpg_prob0.5.pth` and `blur_jpg_prob0.1.pth` from the authors' links, in `data/weights/cnndetection/`; they hold only tensors, an optimiser state and a step count, and load with `weights_only=True`.

## Running it

```bash
python scripts/build_notebooks.py 01 --dir attacks/notebooks --execute           # quick: 6 videos, 40 images
PVD_QUICK=0 python scripts/build_notebooks.py 01 --dir attacks/notebooks --execute
```
