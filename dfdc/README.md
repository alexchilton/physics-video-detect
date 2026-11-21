# DFDC tutorial: what the Deepfake Detection Challenge winners did, and what it teaches

A teaching companion to the main project.
The main project asks whether physics can expose AI-generated video *without* faces.
This folder looks at the most famous *face* deepfake competition: Kaggle's Deepfake Detection Challenge (DFDC, 2020, USD 1 M prize pool, 2,114 teams).
It explains what the top five did, rebuilds the winner's recipe at laptop scale on 400 labelled videos, runs the real winning model, and tests whether a face-swap detector catches fully generated people.

## The story in five lines

1. Every DFDC fake is a real video with one actor's face replaced by another's; everything else is the original's.
2. The winners all cropped faces, fine-tuned big ImageNet CNNs (mostly EfficientNet-B7), hid parts of the face during training, and averaged frame scores with care.
3. On a public test set made the same way as the training data, the best models looked excellent.
4. On the hidden test set, half real internet video, the winner reached 65% accuracy; on the internet half alone its log loss was 0.66, close to a coin (0.69).
5. The lesson carries straight over to the main project: a detector learns the fakes and cameras it was trained on.

## Notebooks

| notebook | what it teaches | runs |
|---|---|---|
| [`01_the_challenge`](notebooks/01_the_challenge.ipynb) | how a face swap is made, the fake-minus-original map that shows exactly where the manipulation is, log loss by worked examples, the public/private shake-up, the top five side by side, a metadata leak measured on the sample | CPU, minutes |
| [`02_mini_winner`](notebooks/02_mini_winner.ipynb) | three levels of leakage measured on one model, fine-tuning with and without landmark blackout, six frame-to-video aggregation rules, Grad-CAM tested against the true swap region | Apple MPS / GPU, ~30 min |
| [`03_winner_and_beyond`](notebooks/03_winner_and_beyond.ipynb) | the real 1st-place EfficientNet-B7 on the sample, its Grad-CAM against the swap, and whether it catches fully generated people (Sora, Kling, ModelScope, CogVideo, SVD) | Apple MPS / GPU, ~20 min |

Background: [`docs/winners.md`](docs/winners.md) has every number about the competition with its source (paper, Meta's blog, the winners' code and write-ups); unverified points are marked.
Diagrams: [`docs/diagrams/`](docs/diagrams/) ([face swap](docs/diagrams/face_swap.png), [1st-place pipeline](docs/diagrams/winner_pipeline.png), [leakage](docs/diagrams/leakage.png)).

![1st place pipeline](docs/diagrams/winner_pipeline.png)

## The top five in one table

| place | team | private log loss | public rank | core idea |
|---|---|---|---|---|
| 1 | Selim Seferbekov | 0.42798 | 4 | EfficientNet-B7 on face crops, black out eyes / nose / mouth, "confident" frame averaging |
| 2 | \WM/ | 0.42842 | 37 | Xception + WS-DAN: learned attention decides which face part to crop or drop |
| 3 | NtechLab | 0.43452 | 6 | mixup of each fake with its own original (label = amount of fake), 3D conv over 7 frames |
| 4 | Eighteen years old | 0.43476 | 10 | 7 image models + 4 SlowFast video models, thresholded score fusion |
| 5 | The Medics | 0.43711 | 17 | seven 3D CNNs on face tracks + one 2D CNN, plain mean |

Sources: Kaggle leaderboard (CLI), Meta's results post, the winners' repositories; see `docs/winners.md`.

## Lessons learnt

Results of notebooks 02 and 03 are filled in below once they are run.

1. **Leakage first.** A fake shares actor, room and camera with its original. Split by original, never by frame or by video.
2. **Crop to what changed.** The manipulation lives in the face box; everything else is the original's pixels.
3. **Take the easy cue away.** All five winners removed or blended part of the face during training: landmark blackout, attention dropping, CutMix, mixup with the original.
4. **Log loss rewards honest confidence.** One "certain and wrong" answer costs as much as about 90 "not sure" answers; clip or smooth.
5. **Aggregation is part of the model.** How frame scores become a video score changes log loss more than it changes AUC.
6. **Temporal models gave little.** The winner was frame-by-frame; two of five teams found LSTMs failed; 3D convolutions helped slightly.
7. **A familiar test set flatters.** 0.198 on DFDC-style fakes, 0.66 on real internet video, for the same model.
8. **Check the file, not just the pixels.** A header field leaked the label on the sample data.
9. **Test your explanations.** A heatmap is evidence only if it lands on the known manipulated pixels and differs from a randomised model's map.
10. **Model files are code.** The winner's checkpoint is a pickle; it is inspected and loaded weights-only.

## Running it

```bash
# once: accept the competition rules on kaggle.com, then
kaggle competitions download -c deepfake-detection-challenge -p data/dfdc
mkdir -p data/dfdc/x && bsdtar -xf data/dfdc/deepfake-detection-challenge.zip -C data/dfdc/x
curl -L -o data/dfdc/models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
uv pip install -p .venv/bin/python -e ".[dfdc]"          # adds timm for the winner's B7

python scripts/build_notebooks.py 01 --dir dfdc/notebooks --execute                 # QUICK by default
PVD_QUICK=0 python scripts/build_notebooks.py --dir dfdc/notebooks --execute        # full
```

The winner's weights (267 MB, one of seven seeds) download on first use from the author's GitHub release (MIT licence).
Notebook 03 section 3 needs the main project's clips (`python -m pvd.download all`, then notebook 05's manifest).

Code: `src/pvd/dfdc.py` (face detection with OpenCV YuNet, crops, landmark blackout, the winners' aggregation rules, the safe winner loader).

## Data and terms

The DFDC sample videos come from Kaggle after accepting the competition rules; the actors consented to appearing in a deepfake dataset.
Face images appear in the notebooks for teaching; nothing here is used to create manipulated media.
