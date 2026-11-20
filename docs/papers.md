# Reading digest: physics statistics and V-JEPA surprise for generated-video detection

Date: 2026-11-20.
Method: arXiv abs/html pages and the CVPR supplement search result read through a web-fetch tool that summarises pages with a small model.
No paper was read as a PDF, and the summaries can contain extraction errors.
Items marked UNVERIFIED were not confirmed on a page I read.
Numbers marked "as reported" are copied from the fetch result and not re-derived.

## 1. Garrido et al. 2025, arXiv 2502.11831

Source read: arXiv abs page and HTML (appendix A.7, Tables S1 and S3).
Repo page read: github.com/facebookresearch/jepa-intuitive-physics (README only, not the source code).

Mechanism:
V-JEPA is pretrained to predict masked video regions in latent space.
At test time a predictor sees C context frames and forecasts the latent of the next M frames.
The error against the target encoder's latent of the real frames is the "surprise".
Violation-of-expectation: a physically impossible clip should be more surprising than its possible twin.

Surprise definition (HTML, Eq. S2-S3, as reported by the fetch tool):
- The distance is L1 between the predictor output and the target-encoder representation of the true frames.
- Surprise is computed per sliding window position t.
- AvgSurprise is the mean over t. The paper uses it for pairwise (possible vs impossible) comparisons.
- MaxSurprise is the max over t. The paper uses it for single-video classification.
- Window C+M is 16 or 32 frames. Context length was swept over [2,4,6,8,10] x (C+M)/16. Appendix B shows a 2-frame context predicting 14 frames.
- Window stride is 2.
- Frame skip and fps per dataset (Table S3): IntPhys skip 2 (7.5 fps), GRASP skip 10 (5 fps), InfLevel-lab skip 5 (6 fps).
- Pretraining: 16 frames at 5.33 fps, 224x224, ViT-B/L/H (Table S1). Predictor: 12 blocks, width 384.
- Evaluation resolution: not stated in what I read. UNVERIFIED.
- Which encoder layer is compared: not stated in what I read (the text says "representation"). UNVERIFIED.
- Checkpoints: README gives no download links. The config takes `pretrain.folder` and `pretrain.checkpoint`. UNVERIFIED where the weights are.

Numbers we could compare against (pairwise accuracy, V-JEPA ViT-H, Fig. 1A):
- IntPhys 98% [95, 99].
- GRASP 66% [64, 68].
- InfLevel-lab 62% [60, 63].
- Smallest model (115M) above 85% on IntPhys.
- IntPhys object permanence: V-JEPA-L 85.7 vs untrained 51.4 (Fig. 2A).
- Baselines VideoMAEv2 (pixel prediction), Qwen2-VL, Gemini 1.5 Pro: "marginally above untrained", exact values only in Figs. 1A, S9-S11. I did not read those figures.
- IntPhys challenge numbers: Tables S4, S5. Not read.

Examples we could reproduce cheaply:
- IntPhys possible vs impossible pairs: object permanence, shape consistency (continuity). Cheap because the unit is one pair and a clip is short.
- The repo says it ships `data_intphys.tar.gz`. The README describes its content as `performance.csv` and `raw_surprises/*.pth` (precomputed surprises, not videos). So we can re-plot their surprise curves without a GPU. UNVERIFIED that it contains no video.
- Raw IntPhys, GRASP, InfLevel-lab URLs: the paper gives citations only. I did not find direct URLs. UNVERIFIED. (IntPhys is hosted by the Cognitive Machine Learning group, from memory, not checked.)
- Repo license is CC-BY-NC.

Explainability and visualisation:
- Surprise-over-time curves per video pair and per-property bar charts (Fig. 2, S7-S8). `figures.ipynb` in the repo regenerates them.
- No saliency or surprise maps in what I read.

Caveats the paper reports:
- No gain over untrained networks on GRASP color constancy, solidity, collision.
- IntPhys solidity and collision near chance.
- Worse when the violation happens behind an occluder.
- InfLevel gravity and solidity need a context event the model cannot see.
- Single-video IntPhys accuracy for V-JEPA-L is far from human level (Table S5).
- Untrained networks use spurious features on GRASP.
- Gemini refused 10-15% of queries (counted as errors).
- It is a V-JEPA 1 paper. It says nothing about generated video.

## 2. "Improving the physics of video generation with VJEPA-2 reward signal", arXiv 2510.21840

Source read: abs page and HTML (a 2-page technical report).

Mechanism:
MAGI-1 generates the next chunk of video.
VJEPA-2 predicts the latent of that chunk from the earlier frames.
The similarity of prediction and actual latent is the reward.
The reward is used as guidance (a gradient term added to the score) and for best-of-16 selection.

Score definition (Eq. 1):
- S = sim(P(E(x_<t)), E(G(x_<t, text))), with sim = cosine similarity.
- Best-of-N keeps the sample with the lowest average surprise.
- Layers, window sizes, resolution, checkpoint: not in this report.

Numbers (Table 1, PhysicsIQ score, higher is better):
- V2V: MAGI-1 56.31, with VJEPA-2 62.64 (+6.33).
- I2V: MAGI-1 30.23, with VJEPA-2 36.86 (+6.63).
- Abstract says "~6%" and winner of ICCV 2025 Physics-IQ Challenge.

Examples we could reproduce cheaply: none. It needs MAGI-1 and a GPU.
Explainability: none.
Caveats: very short report, no ablations, no variance, single benchmark.

## 3. Yuan et al., "Inference-time Physics Alignment of Video Generative Models with Latent World Models", arXiv 2601.10553 (CVPR 2026)

Source read: arXiv HTML v2 in full except Table 7's column layout. The CVPR supplement PDF returned HTTP 403, so I did not read the supplement itself.
The "supplement ablation" is in the arXiv appendix (Table 7, Appendix D).

Mechanism:
It extends item 2. WMReward repurposes V-JEPA-2 surprise as a reward for best-of-N and for guided denoising.
Autoregressive generators (MAGI-1): earlier denoised chunks are the context, the predictor forecasts the next chunk.
Holistic generators (vLDM): sliding windows over the whole video, surprise averaged.

Surprise definition:
- Distance: cosine, per window: 1 - cos(predicted future latent, encoder latent of the real future) (Eq. 6).
- L1 appears only in the V-JEPA pretraining loss (Eq. 3).
- Aggregation: mean over valid windows. No max. No other normalisation described.
- Checkpoint: V-JEPA 2 ViT-giant (ViT-huge also tested). Input 256x256.
- Setting used for all experiments (appendix): window 16, context 8, stride 8.
- Layers used: not stated. UNVERIFIED.
- V-JEPA's own fps: not stated. Generator fps is 24 (MAGI-1) and 8 (vLDM).
- Guidance scales: 0.005 (MAGI-1), 0.003 or 0.001 (vLDM).

Numbers (Table 1, PhysicsIQ):
- V2V MAGI-1: 55.22 baseline, 60.34 best-of-16, 62.00 with guidance plus best-of-N (body text). Abstract and challenge score: 62.64.
- I2V vLDM: 27.76, 32.90, 33.44. I2V MAGI-1: 29.77, 36.56. I2V Sora2: 42.30, 46.43.
- The v1 and v2 abstracts disagree (62.64 vs 62.0). Item 2 gives MAGI-1 baselines of 56.31 and 30.23 versus 55.22 and 29.77 here. I cannot say why.
- Human study (Table 2): physics win rate 54.9% (MAGI-1 V2V) and 53.1% (vLDM I2V), about 198 annotations per setting.
- Other rewards: VideoMAE and Qwen2.5/3-VL gave smaller or negative gains. Qwen2.5-VL lost 4.78 points on MAGI-1 I2V.

Design-choice ablation (Table 7, best-of-16, V2V MAGI-1 score):
- ViT-giant best row: 60.78 at window 32, context 16, stride 16, FPS 24.
- Other ViT-giant rows 59.91 to 60.34. ViT-huge rows 57.09 to 60.04.
- Window, context and stride move the score by about 1-3 points. Bigger backbone helps.
- The column alignment of the table was ambiguous in the extraction. Check the PDF before quoting a specific row.
- The text says the transfer is "relatively stable" over C, M, stride.
- Not found: an ablation of L1 vs L2, max vs mean, or resolution. UNVERIFIED that none exists.

Examples we could reproduce cheaply:
- The detector use is ours: score real vs generated clips with the same windows. Their ablation grid (window 16/32, context 8/16, stride 8/16) is a cheap sweep on a small clip set.
- Time reversal: not in this paper.
- Our task is not tested here: surprise of real vs generated clips. They only rank generated samples against each other.

Explainability: none beyond score tables.

Caveats (Appendix D, Section 5):
- Surprise is a proxy. It also picks up other perceptual factors (entangled).
- Fails on abrupt events (fluid overflowing a bottle), mirror reflections, siphons.
- Weak coverage of weight and friction.
- Early denoising estimates are blurry so early rewards are unreliable.
- Guidance costs about 5x runtime.
- One benchmark, small human study.

## 4. MoE-JEPA, arXiv 2609.16778 (ECCV 2026 workshop)

Source read: abs and HTML.

Mechanism:
Image (not video) forensics.
V-JEPA 2 ViT-L is a semantic backbone, the last 3 MLPs are replaced by residual mixture-of-experts, tokens are pooled with gated-attention MIL.
A second branch (BayarConv then conv blocks) extracts high-frequency noise traces.
A learned gate fuses the two streams.

Surprise definition: none. It does not use V-JEPA's predictor or any surprise. It fine-tunes the encoder as a feature extractor.
Checkpoint: facebook/vjepa2-vitl-fpc64-256. 480M parameters total, 380M active. 1 shared plus 6 routed experts, top-2.

Numbers (as reported):
- SID-Set overall accuracy 95.54 (MoE-JEPA) vs SIDA-13B 93.60, SIDA-7B 93.50, CNNSpot 82.60.
- Ablation: baseline 80.27, semantic-only 95.50, full 95.54. The noise stream mainly helps tampered images (+10 points).
- RRDataset overall: DRCT-ConvB 89.59 best, MoE-JEPA 84.11 second. The "best on re-digitalized" claim was not clear in the extraction.

Examples we could reproduce cheaply:
- A linear probe on frozen V-JEPA 2 features for real vs generated frames is a cheap baseline. The paper does not report a frozen-feature probe. UNVERIFIED.
- Code is said to be on GitHub. I did not find or check it.

Explainability: none. The authors list localisation maps from routed tokens as future work.

Caveats:
- Images only, so it says nothing about temporal physics.
- Self-reported, workshop paper.
- Internal inconsistencies noticed in the extraction (Gram-Net tampered 98.60 vs 89.90, linear vs MLP head, frozen vs trainable layers).
- The robustness claim is attributed to V-JEPA initialisation without a controlled test.
- Ignore the number if it conflicts with the PDF. I read an extracted table.

## 5. ReStraV, arXiv 2507.00583 (NeurIPS 2025)

Source read: abs and HTML up to character 100000 of 149313. Appendix B and C (video length, scene cuts) were not read.

Mechanism:
Natural video trajectories become straighter in a good encoder's representation space ("perceptual straightening").
Generated video is less straight.
Take 24 frames, embed them, measure step lengths and turning angles, classify the statistics.

Score definition:
- Frames: 24 per video over a 2 s window. Resolution 224x224. Source videos are 2-5 s at 12-30 fps.
- Encoder: DINOv2 ViT-S/14, final block. Per frame 384 CLS plus 196 patch tokens, flattened to 75,648 numbers.
- Step: d_i = L2 norm of z_{i+1} - z_i.
- Curvature: theta_i = angle between consecutive steps (arccos of normalised dot product), in degrees.
- Features: 21 numbers (7 raw distances, 6 raw curvatures, mean/min/max/variance of each). The text also says an 8-dimensional statistic vector.
- Classifier: two-layer MLP 64-32 was best. Also tested LR, GNB, RF, GB, SVM.
- Not a V-JEPA method and no predictor.

Numbers (as reported):
- VidProM MLP: 94.17% accuracy, 96.48 F1, 98.63 AUROC, 48 ms per video. The abstract says 97.17% accuracy and the table says 97.06%. The sources disagree. Use AUROC 98.63 and quote the accuracy with the source named.
- VideoSwin on VidProM: seen 77.91 vs ReStraV 97.05. Unseen 62.44 vs 89.45. Future (Sora) 60.70 vs 80.05.
- GenVidBench Main: 93.01 vs 67.27 (VideoSwin).
- Zero-shot Veo3 (200 vs 200): 83.2%.
- Physics-IQ matched pairs: Pika 97.5, Runway 94.9, Sora 99.0. Gemini 1.5 Pro (Motamed et al.): 74.8, 80.5, 55.6.
- DINOv2 curvature gap real minus fake: 45.46 degrees (Fig. 2).

Examples we could reproduce cheaply:
- Compute the 24-frame DINOv2-S curvature on our clips. About 44 ms per video forward, CPU-feasible for small sets.
- Physics-IQ matched real vs generated pairs. Data public: github.com/google-deepmind/physics-IQ-benchmark (see section 7).
- VidProM: not checked for availability. UNVERIFIED.

Explainability and visualisation:
- Fig. 2 pixel vs DINOv2 trajectories, Fig. 3 curvature geometry, Fig. 4 t-SNE of curvature trajectories, Fig. 5 feature distributions, Appendix feature importance and trajectory samples.

Caveats (authors'):
- Metric is invariant to time reversal, so it cannot see the arrow of time.
- Goodhart risk: a generator could be trained against curvature.
- Plants/stochastic content blurs the signal.
- Image baselines are not a like-for-like comparison.
- Newer generators may close the gap.
- Text and table disagree (Plants 93.96 vs 96.96).

## 6. JEPA-SCORE, arXiv 2510.05949

Source read: abs and HTML v1.

Mechanism:
The JEPA anti-collapse term encodes the data density.
Density is estimated in closed form from the encoder's Jacobian.

Score definition (Eq. 5):
- JEPA-SCORE(x) = sum over k of log sigma_k(J_f(x)), where sigma_k are the singular values of the Jacobian of the encoder output w.r.t. the input.
- Higher means a more likely sample.
- Implementation: `torch.autograd.functional.jacobian`, `torch.linalg.svdvals`, clip at 1e-6, log, sum.
- Tested on I-JEPA, DINOv2, MetaCLIP (images).
- V-JEPA video use: not tested in the paper. A video Jacobian is very large, so cost is a HYPOTHESIS to measure, not a number.

Numbers:
- Gaussian mixture toy: Pearson r with true log p between 0.64 and 0.94 (dim 64-512, 512-4096 samples).
- ImageNet versus MNIST and Galaxy: unseen sets get much lower scores (Fig. 3).
- No quantitative real-data benchmark.

Examples we could reproduce cheaply:
- The Gaussian-mixture toy, on CPU in minutes.
- A per-frame JEPA-SCORE of real vs generated frames with a small image encoder (DINOv2-S is the cheap case). The paper did not test generated images. This is our experiment, not theirs.

Explainability: Fig. 7 plots the top singular vectors of the Jacobian for example images. That is a built-in saliency-like view.

Caveats (authors'):
- "Only a first step." Large-model validation is qualitative.
- Theory assumes the loss is minimised.
- Density is recovered only up to rescaling within level sets when the encoder is not bijective (Lemma 2).
- Cost of full Jacobian SVD is not discussed.

## 7. Physics-IQ, Motamed et al., arXiv 2501.09038

Source read: abs and HTML v3.

Mechanism:
Real 30 fps, 3840x2160 videos of physical scenarios, three camera views, two takes each.
The model is given the start of a clip and must continue it.
The generated continuation is compared to the real continuation.

Scoring (four metrics, summed):
- Spatial IoU: where motion occurs (binary motion maps collapsed over time with max).
- Spatiotemporal IoU: where and when (frame by frame).
- Weighted spatial IoU: how much motion at each place (sum of pixel-wise min over sum of pixel-wise max).
- MSE: pixel error, entered with a negative sign.
- The total is normalised so that "physical variance" (the second real take against the first) equals 100.
- Physical variance row (Table 1): spatial IoU 0.678, spatiotemporal IoU 0.535, weighted spatial IoU 0.577, MSE 0.002, score 100.0.
- This is a continuation-match score, not a plausibility classifier.

Numbers for fluid dynamics and thermodynamics:
- Not found. The fetch said the per-category results appear only in Fig. 6 as an image. I could not read the values. UNVERIFIED.
- Abstract: models tested include Sora, Runway, Pika, Lumiere, SVD, VideoPoet. Physical understanding is "severely limited" and unrelated to visual realism.

Examples we could reproduce cheaply:
- Fluid and thermodynamics scenarios are real clips. Data and code: github.com/google-deepmind/physics-IQ-benchmark, project page physics-iq.github.io (both given in the paper, not opened by me).
- ReStraV already used Physics-IQ pairs (section 5), so a direct comparison with our features is possible.

Caveats: the benchmark scores continuation overlap, so a plausible but different continuation is penalised (HYPOTHESIS, from the score definition).

## Cross-paper observations

- Garrido uses L1 and max/mean over windows. Yuan uses cosine and mean only. We do not know which separates real from generated better. That is an experiment, not a fact.
- Stride and window settings differ (stride 2 and window 16/32 versus stride 8 and window 16). Yuan finds the score changes by about 1-3 points on their task. That is evidence about their reward task, not about detection.
- ReStraV's detection result on Physics-IQ pairs (94.9-99.0%) is the nearest published number to our task. It uses DINOv2, not V-JEPA surprise.
- No paper I read reports V-JEPA surprise as a detector of generated video. Treat that as an observation from these seven papers only. I did not search further.

## (a) Ranked additions to our notebooks

1. Real vs generated surprise curves on matched Physics-IQ pairs, V-JEPA 2 with Yuan's setting (window 16, context 8, stride 8) and Garrido's L1 mean/max. Tests whether surprise separates the classes at all. Cost: one GPU session, small clip set.
2. Distance ablation on the same clips: L1 vs L2 vs cosine, mean vs max. Tests which Garrido/Yuan choice matters for detection. Cost: no extra forward passes if the latents are cached.
3. ReStraV curvature features (DINOv2-S, 24 frames, 224x224) as a cheap baseline beside surprise. Tests whether surprise adds anything over trajectory geometry. Cost: about 44 ms per video, CPU-possible.
4. Time-reversal check: surprise and curvature on forward vs reversed clips. ReStraV says curvature is blind to it. Surprise should not be. Tests whether our feature sees the arrow of time. Cost: free, same clips.
5. Re-plot the Garrido IntPhys raw surprises from the repo archive (possible vs impossible). Gives a sanity reference curve before our own data. Cost: CPU only. Check that the archive holds the .pth surprises.
6. Window, context, stride and fps sweep (Yuan Table 7 grid, plus Garrido stride 2). Tests how fragile our detection is to settings. Cost: low if latents are cached per frame, high if not.
7. Frame-level JEPA-SCORE with a small image encoder as a likelihood feature. Tests whether generated frames are less likely. Cost: Jacobian SVD per frame, measure before committing.
8. Frozen V-JEPA 2 feature linear probe (real vs generated) as the supervised ceiling for item 1. MoE-JEPA fine-tunes; a frozen probe is not reported there. Cost: one feature pass plus logistic regression.

## (b) Ideas ledger

- Latent prediction error as plausibility signal (Garrido): could we have derived it? Partly, from the V-JEPA training loss itself: the loss is already a prediction error, so reusing it at test time follows.
- Cosine instead of L1 for the reward (Yuan): not derivable from our notes. Needs a test of which distance gives a smoother gradient for guidance. Not obvious.
- Sliding-window mean surprise as a clip score (Yuan, Garrido Avg): derivable from needing a fixed-length summary of a variable-length curve.
- Max over windows for single videos, mean for pairs (Garrido): derivable only after seeing that pairs cancel clip-level offsets. Not obvious in advance.
- Representation straightening as a generated-video cue (ReStraV): not derivable from V-JEPA. It comes from the neuroscience straightening hypothesis. We could have reached it from "real motion is smooth in latent space".
- Curvature and step-length statistics as a 21-number feature vector (ReStraV): derivable from the trajectory view once chosen.
- Density from the Jacobian singular values (JEPA-SCORE): not derivable without the anti-collapse theory. It would not occur to us from engineering alone.
- Noise-stream fusion beside a semantic backbone (MoE-JEPA): derivable from the known fact that generators leave high-frequency traces.
- Reward from a world model as best-of-N selector (Yuan): derivable from using any scorer as a ranker.
- Continuation scoring against a second real take as the 100 point (Physics-IQ): derivable from needing a noise ceiling. A useful idea for us: we need a real-vs-real baseline score.

## (c) Explainability for video detectors and video transformers

Sources: the arXiv abstract pages named below, read through the fetch tool. I read abstracts only, not the full papers, so the "when trustworthy" lines are my reading of the abstracts plus general knowledge, and are marked where they go beyond the abstract.

- Grad-CAM (arXiv 1610.02391): gradient-weighted map from the last convolutional layer. The abstract claims faithfulness and class-discrimination for CNNs. It is for CNN feature maps. For a ViT or V-JEPA there is no convolutional map, so applying it needs a token-grid choice and is UNVERIFIED there. Use it only after the sanity check below.
- Sanity checks for saliency (arXiv 1810.03292): the abstract says some saliency methods do not depend on the model or the data. Trust any saliency map only after a model-weight randomisation test and a label-randomisation test. The abstract does not say which methods fail. I did not read the table.
- Attention rollout and attention flow (arXiv 2005.00928): the abstract says raw attention is an unreliable explanation and rollout/flow correlate better than raw attention with ablation and gradient importance. Trustworthy for token-level relevance in transformer classifiers when checked against an ablation. Not for the surprise score, which is a predictor error and not a classification.
- Transformer relevance propagation (Chefer et al., arXiv 2012.09838): the abstract reports an advantage over attention-based baselines on visual transformers. The abstract does not name rollout or Grad-CAM. Candidate for a ViT classifier head, e.g. a probe on V-JEPA features. Does not apply to the cosine surprise without adaptation.
- RISE (arXiv 1806.07421): black-box, random-mask probing, scored with deletion and insertion. Trustworthy when you can afford thousands of forward passes. Our setting is a scalar surprise or a probe score, so a masked-patch response map is possible. Cost scales with clip length. The abstract covers images only. A video version is our extension, UNVERIFIED.
- Integrated Gradients (arXiv 1703.01365): attribution with sensitivity and implementation invariance. Trustworthy when the baseline input is meaningful. For video, choosing the baseline (black, blurred, time-shuffled) is the open choice. The abstract does not discuss baselines. That is general knowledge.
- TCAV (arXiv 1711.11279): tests sensitivity of a prediction to a human-named concept direction in activation space. Useful for questions like "does the probe use motion blur or texture". It needs labelled concept clips. The abstract shows images only.
- Latent trajectory plots (ReStraV, arXiv 2507.00583, Figs. 2-4; Garrido, Fig. 2): PCA, t-SNE or curvature curves of embeddings. They are descriptive, not causal. Trustworthy as a summary of the data, not as proof of what the model uses. t-SNE distances in particular are not metric.
- JEPA-SCORE singular vectors (arXiv 2510.05949, Fig. 7): shows the Jacobian's top singular vectors per image. The authors say validation is qualitative only, so treat as illustrative.
- Not read and so not recommended here: Grad-CAM variants (Grad-CAM++, Score-CAM), video-specific explainers, and DINO-style attention maps. I did not fetch these. UNVERIFIED.

Working rule from the sources: any map should pass a randomisation check (1810.03292) and a deletion/insertion check (1806.07421) before it appears in a notebook.

## Not verified / not done

- No source code was read (the jepa-intuitive-physics repo README only).
- The CVPR 2026 supplement returned HTTP 403. The ablation reported is from the arXiv appendix.
- Physics-IQ per-category fluid and thermodynamics numbers were not recoverable from the text.
- IntPhys, GRASP, InfLevel-lab, VidProM download URLs were not confirmed.
- V-JEPA layer choice for surprise is not stated in any page I read.
- ReStraV appendices B and C were not read.
