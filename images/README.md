# AI-generated images

What does an AI-image detector learn from a famous benchmark: the generator, or the file format?

## Notebooks

| notebook | what it teaches | runs |
|---|---|---|
| [`01_fake_or_jpeg`](notebooks/01_fake_or_jpeg.ipynb) | GenImage's format leak (every real image a JPEG, every generated one a PNG), detectors that never look at the picture, JPEG blockiness, a frozen CLIP ViT-L/14 + linear probe (the UnivFD recipe) before and after equalising format and size, leave-one-generator-out | Apple MPS / GPU, about 25 min (CLIP features cached) |
| [`02_which_generator`](notebooks/02_which_generator.ipynb) | generator attribution with the cached CLIP features: confusion matrix, raw vs equalised files, leave-one-generator-out (does it notice a new generator?), transfer to the Unbiased copies | CPU, about 2 min (needs the 01 cache) |
| [`03_synthbuster`](notebooks/03_synthbuster.ipynb) | Synthbuster (Bammey 2023): 9 newer generators (DALL·E 3, Midjourney v5, Firefly, SD-XL ...) against the GenImage CLIP probe and Wang's ResNet-50 at fixed false-alarm rates; control: real video frames at the same threshold | MPS, about 15 min (features cached after the first run) |

## Data

* **Tiny GenImage** (Kaggle `yangsangtai/tiny-genimage`, CC BY-NC-SA 4.0): 35,000 images; 7 generators (ADM, BigGAN, GLIDE, Midjourney, SD 1.5, VQDM, Wukong), each with 2,500 of its own ImageNet real images and 2,500 generated ones.
* **Unbiased Tiny GenImage** (Kaggle `cartografia/unbiased-tiny-genimage`, CC BY-NC-SA 4.0): 23,328 images, all JPEG, built to remove the format leak.

## Results (notebook 01, run 2026-11-21)

AUC, real vs generated. Probes are scored leave-one-generator-out: each generator is scored by a probe that never saw it.

| detector | what it sees | AUC |
|---|---|---|
| PNG or not | 1 number from the file header | **1.000** |
| file facts | format, size, aspect, bytes per pixel, JPEG table | 1.000 |
| size only | width, height, aspect, square | 0.976 |
| file facts trained on Tiny, scored on "Unbiased" | the same 8 numbers | 0.783 |
| size only, fitted on "Unbiased" (leave-one-generator-out) | 4 numbers | **0.737** |
| JPEG blockiness | 1 number from the pixels | 0.675 |
| CLIP probe, images as distributed | 768 CLIP features | 0.952 [0.948, 0.956] |
| CLIP probe, equalised (centre crop 224 + JPEG q96 for both classes) | the same | 0.926 [0.920, 0.933] |
| CLIP probe trained on raw Tiny, scored on "Unbiased" | the same | 0.915 |
| CLIP probe trained on equalised Tiny, scored on equalised "Unbiased" | the same | 0.929 |

* **The benchmark is solved by the file header.** One bit (PNG or not) separates real from generated perfectly on Tiny GenImage.
* **"Unbiased" removes the format but keeps the size.** Every image is JPEG, yet width, height and aspect alone still score 0.737: generated images are square at 256 or 512 px, real ImageNet images are about 500 px with varied aspect.
* **CLIP mostly sees the picture, not the file.** Equalising format and size costs the CLIP probe only 0.026 AUC (0.952 to 0.926), and the equalised probe transfers to the "Unbiased" set at 0.929. CLIP's own preprocessing (resize and crop to 224) already discards most of the size leak.
* **The spread between generators is the honest answer.** CLIP probe, equalised, per held-out generator: BigGAN 0.969, GLIDE 0.982, ADM 0.946, SD 1.5 0.924, VQDM 0.910, Wukong 0.892, Midjourney **0.876**. The newest, most photographic generator is the hardest.

Caveats: Tiny GenImage is a 2.6% sample of GenImage; 500 images per generator and class for the probe; one seed. The equalising step also removes some genuine generator traces; the 0.026 drop is an upper bound on the leak CLIP used.

## Literature

Grommelt et al. 2024, "Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets", first reported the format leak in GenImage.
Ojha et al. 2023 (UnivFD), "Towards Universal Fake Image Detectors that Generalize Across Generative Models", introduced the frozen-CLIP linear probe.

## Measured in notebook 02 (generator attribution, 2026-11-21)

* **Naming the generator:** CLIP probe, 8 classes (7 generators + real), equalised images: balanced accuracy 76.3% (chance 12.5%). BigGAN 93%, ADM 91%; SD 1.5 and Wukong (a fine-tuned SD) 54-56%, confused with each other 19% of the time.
* **Part of the fingerprint is the file:** 82.0% on raw files.
* **An unseen generator is not noticed:** held out of training, it is flagged "unknown" in 7-19% of images (5% for known ones) and otherwise given a wrong name; Midjourney is called real 43% of the time.
* **Known generators survive a re-save:** Tiny -> Unbiased JPEG copies, 82.9% (7 classes, fakes only).

## Measured in notebook 03 (Synthbuster, 1,000 images per generator, 2026-11-22)

* **CLIP probe (trained on GenImage):** catches 64-95% per generator at 5% false alarms, but flags 63.5% of real video frames at the same threshold: HYPOTHESIS: it separates "ImageNet photo" from everything else (the control frames also differ in codec and scale). The numbers cannot be read as detection without the matched RAISE-1k reals (registration form; not downloaded).
* **Wang ResNet-50 (ProGAN):** flags 2.3% of real video frames (calibrated), catches 0.2-15% of most generators; SD 2 40.6%; DALL·E 3 AUC 0.292 (scored more real than real).

Data: `curl -L -o data/synthbuster/synthbuster.zip 'https://zenodo.org/records/10066460/files/synthbuster.zip?download=1'` (12.37 GB, CC BY-NC-SA 4.0); the notebook reads the PNGs from the zip.
