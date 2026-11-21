# AI-generated images

What does an AI-image detector learn from a famous benchmark: the generator, or the file format?

## Notebooks

| notebook | what it teaches | runs |
|---|---|---|
| [`01_fake_or_jpeg`](notebooks/01_fake_or_jpeg.ipynb) | GenImage's format leak (every real image a JPEG, every generated one a PNG), detectors that never look at the picture, JPEG blockiness, a frozen CLIP ViT-L/14 + linear probe (the UnivFD recipe) before and after equalising format and size, leave-one-generator-out | Apple MPS / GPU, about 25 min (CLIP features cached) |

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
