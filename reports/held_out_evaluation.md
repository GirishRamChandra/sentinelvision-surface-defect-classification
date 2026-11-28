# SentinelVision held-out evaluation

## Integrity audit

The audit verified the release archive and 3,600 member digests, regenerated
the Task 03 split in memory, and matched every per-split CSV to the combined
manifest. Active counts are 1,150 training, 289 internal validation and 360 test,
with one related training image excluded. There were no crossing file hashes,
decoded RGB hashes, exact reflected copies, or previously identified related
groups. The audit recorded SHA-256 for all six Task 03 checkpoints and the
original selection file. The earliest highest macro-F1 epoch matched each
checkpoint and the fixed architecture order reproduced the ResNet-18 selection.

The Task 03 trainer constructs only training and internal-validation loaders.
Training uses training-only reflections. Pretrained models use fixed ImageNet
normalization, and evaluation uses deterministic resizing. There is no learned
preprocessing step. Fresh checkpoint inference with Task 03 FP16 evaluation
reproduced internal macro F1 of 0.972646, 1.000000 and 1.000000 using independent
scikit-learn metrics. The replay and duplicate checks found no material
evidence of leakage or implementation error. The archive provides no
production-run or coil lineage, so undiscovered dependence remains possible.

## Clean test results

All models ran on the same 360 images at 224 × 224 using frozen best
checkpoints. The checkpoint selected in Task 03 remains ResNet-18.

| Model | Correct | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Macro OvR AUC | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 358/360 | 0.994444 | 0.994490 | 0.994444 | 0.994444 | 0.994444 | 0.999741 | 0.049462 |
| ResNet-18 | 359/360 | 0.997222 | 0.997268 | 0.997222 | 0.997222 | 0.997222 | 0.999963 | 0.010312 |
| EfficientNet-B0 | 355/360 | 0.986111 | 0.986362 | 0.986111 | 0.986035 | 0.986035 | 0.999926 | 0.054312 |

| Model | Accuracy 95% CI | Macro F1 95% CI | Median / p95 latency (ms) | Checkpoint (MiB) | Parameters | Peak allocated / reserved (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Custom CNN | 0.98611–1.00000 | 0.98610–1.00000 | 0.48 / 0.61 | 0.38 | 98,166 | 217.95 / 238 |
| ResNet-18 | 0.99167–1.00000 | 0.99166–1.00000 | 2.03 / 2.36 | 42.72 | 11,179,590 | 266.90 / 302 |
| EfficientNet-B0 | 0.97222–0.99722 | 0.97199–0.99722 | 7.83 / 13.97 | 15.58 | 4,015,234 | 373.25 / 530 |

The percentile bootstrap uses 2,000 seed-42 replicates, resampling within each
true class with replacement at its original count (60). A multinomial draw of
predicted classes implements the equivalent resampled confusion counts. The
intervals condition on this balanced dataset and the frozen checkpoints.
Rare errors, dependence between samples, and acquisition changes limit their
interpretation.

The RTX 5050 latency benchmark measures FP32 batch-one forwards with a
resident 224 × 224 synthetic tensor and host wall-clock timing after 25
warm-ups. Each of 100 trials synchronizes CUDA after inference. The timing
excludes image decoding, preprocessing, transfer and Grad-CAM. Batch-32
allocator peaks were recorded separately with the model already resident and
include model weights and live tensors. Driver memory and other processes
are outside these measurements.

### ResNet-18 confusion matrix and per-class scores

Rows are actual labels. Columns are predicted labels, in the same order.

| Actual | Crazing | Inclusion | Patches | Pitted surface | Rolled-in scale | Scratches | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crazing | 60 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| Inclusion | 0 | 60 | 0 | 0 | 0 | 0 | 0.9836 | 1.0000 | 0.9917 |
| Patches | 0 | 0 | 60 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| Pitted surface | 0 | 0 | 0 | 60 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| Rolled-in scale | 0 | 0 | 0 | 0 | 60 | 0 | 1.0000 | 1.0000 | 1.0000 |
| Scratches | 0 | 1 | 0 | 0 | 0 | 59 | 1.0000 | 0.9833 | 0.9916 |

## Confidence and explanations

ResNet-18 raw held-out top-label ECE was 0.003095 with 15 equal-width bins.
The multiclass Brier score was 0.004994, using the sum of squared class
probability errors averaged over images. Mean confidence was 99.74% for
correct predictions, and the sole mistake had 90.82% confidence. Internal
validation ECE was 0.003109 and its Brier score was 0.000954. With no observed
validation errors, a scalar temperature would drive cross-entropy toward zero
by sharpening scores, and there was insufficient evidence to estimate
behavior on mistakes. Temperature fitting and abstention threshold selection
were skipped. The coverage plot is descriptive and supplies no deployment
cutoff. Softmax scores are conditional model outputs. [Temperature scaling](https://proceedings.mlr.press/v70/guo17a)

Grad-CAM differentiates the target logit using the activations at
`layer4[-1].conv2`. It spatially averages channel gradients, applies ReLU to
the weighted activation sum, resizes bilinearly, and normalizes to [0, 1].
All seven maps were finite and 200 × 200, with output changes for the next
class index and after seed-42 reinitialization of the final convolution and
classifier in a separate model. Mean absolute map differences were 0.459
for target change and 0.277 for randomization. The lexicographically first
source path in each class plus all incorrect predictions yields seven unique
examples, including `scratches_246.jpg` predicted as inclusion. Explanation
maps give coarse model attribution. Bounding-box overlap was outside this
run, and causal or localization accuracy remains unverified.
[Grad-CAM method](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)

## Robustness

The frozen checkpoint was run on all 360 held-out images at each setting.
Noise uses the same seed-42-plus-image-index normal draw scaled to each
standard deviation. Blur settings are the Pillow Gaussian radius in pixels.
Brightness and contrast settings multiply the original level or contrast.
JPEG settings are re-encoding quality values with chroma subsampling disabled.
Each experiment applies one perturbation before normalization.

| Perturbation | Low / medium / high setting | Accuracy at high | Macro F1 at high | Accuracy / F1 drop at high (pp) |
| --- | --- | ---: | ---: | ---: |
| Gaussian noise | σ 5 / 15 / 30 intensity levels | 55.83% | 48.49% | 43.89 / 51.23 |
| Gaussian blur | 0.75 / 1.5 / 3 pixels | 44.72% | 32.02% | 55.00 / 67.71 |
| Brightness | 0.75 / 0.50 / 0.25 | 57.78% | 47.47% | 41.94 / 52.25 |
| Contrast | 0.75 / 0.50 / 0.25 | 37.22% | 29.76% | 62.50 / 69.96 |
| JPEG | 70 / 35 / 10 quality | 53.89% | 41.92% | 45.83 / 57.80 |

These synthetic stress tests measure sensitivity on one dataset. Evidence of
industrial reliability would require representative independent field data.

## Artifacts

`results/task04/` contains the audit, run metadata, model-level metrics and
bootstrap intervals, per-image scores, ROC and class tables, confidence and
robustness CSVs, explanation arrays and images, and paired PNG/PDF figures.
The dataset license remains Unknown. The dataset and generated image
artifacts are kept in ignored local directories.
