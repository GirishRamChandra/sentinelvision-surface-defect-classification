# SentinelVision technical implementation report

## Abstract

SentinelVision compares a grayscale convolutional neural network with ImageNet
transfer learning on six steel surface defect categories. ResNet-18 was
selected on internal validation and classified 359 of 360 held-out images
correctly. The Streamlit dashboard integrates local classification,
Grad-CAM, confidence analysis and synthetic stress tests. Strong contrast
reduction lowered held-out macro F1 by 69.96 percentage points, which
underscores the need for independent production-line validation.

## Introduction, problem and objectives

Crazing, inclusions, patches, pitted surfaces, rolled-in scale and scratches
can differ in scale, texture and orientation. Variations in lighting can make
their appearance less consistent. The project builds reproducible classifiers,
compares their accuracy and inference cost, exposes attribution and uncertainty
signals, and makes the workflow accessible to an inspection operator or reviewer.

## Dataset and methodology

The assigned Kaggle release from Kaustubh Dixit is version 1 of a repackaged
NEU-DET archive. It contains 1,800 200 × 200 JPEG images whose RGB channels are
identical, plus 1,800 detection XML files. The upstream authors are Kechen Song
and Yunhui Yan. The Kaggle metadata lists the license as Unknown. Raw images,
derived visualizations and checkpoints stay in ignored local directories.
[Assigned release](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) ·
[Original benchmark](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/)

The archive and 3,600 files have recorded SHA-256 digests. The two byte-identical
patch images remain grouped in training. The training member of a candidate
near-duplicate pair was excluded, leaving 1,799 active images. Seed-42,
class-stratified group partitioning divides eligible supplied training images
into 1,150 training and 289 internal-validation samples. The supplied validation
folder becomes the 360-image held-out test set. Folder names define classification
labels. Detection XML can include additional classes, and one XML is stored
in a different partition from its corresponding image.
[Dataset audit](neu_dataset.md)

## System and model architecture

The pipeline runs acquisition and validation, deterministic split generation,
model training, checkpoint selection, frozen evaluation, and dashboard
inference. The dashboard reads frozen benchmark artifacts and invokes the same
checkpoint-backed inference and Grad-CAM code for live uploads. Repository-local
checkpoints are the only model inputs.

| Model | Input and architecture | Initial weights | Parameters |
| --- | --- | --- | ---: |
| Custom CNN | Grayscale, four convolution–BN–ReLU–pool blocks, global adaptive pooling, dropout and six logits | Scratch | 98,166 |
| ResNet-18 | Three channels, residual backbone and six-logit linear head | ImageNet V1 | 11,179,590 |
| EfficientNet-B0 | Three channels, EfficientNet backbone, classifier dropout and six logits | ImageNet V1 | 4,015,234 |

All models resize the full image to 224 × 224. Transfer models replicate
grayscale and apply fixed ImageNet normalization. Horizontal and vertical
reflections are training-only. No fitted normalization uses validation or test
images. The two transfer backbones use two frozen epochs with only their
3,078 and 7,686 head parameters trainable, respectively.

## Training configuration

Runs used AdamW with weight decay 0.01, cross-entropy, FP16 autocast with
gradient scaling, batch size 32, two workers and seed 42. The CNN began at
0.001, transfer heads warmed up at 0.001, and full fine-tuning began at 0.0001.
Cosine decay ended at 10% of the initial learning rate. Runs used at most 30
epochs and patience seven. Checkpoints rank by internal validation macro F1.
Exact ties select the earlier epoch, then the fixed comparison order across
architectures. ResNet-18 and EfficientNet-B0 both achieved internal macro F1
1.0 at epoch four. The architecture order selected ResNet-18.

## Evaluation and experimental results

Accuracy counts correct samples. Macro precision, recall and F1 are
unweighted averages over the six classes. Weighted F1 weights by class
support. One-vs-rest ROC AUC is macro-averaged. Log loss uses direct
softmax scores. Confidence intervals use 2,000 class-stratified percentile
bootstrap draws on the frozen predictions. Timings are synchronized
batch-one forwards with preloaded tensors, 25 warm-ups and 100 trials.
App timings also include preparation and transfer.

| Model | Epochs / best | Train and validation time | Test accuracy | Macro F1 | Macro OvR AUC | Median GPU latency | Checkpoint |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 30 / 27 | 59.8 s | 99.44% | 99.44% | 0.999741 | 0.48 ms | 0.38 MiB |
| ResNet-18 | 11 / 4 | 42.6 s | 99.72% | 99.72% | 0.999963 | 2.03 ms | 42.72 MiB |
| EfficientNet-B0 | 11 / 4 | 101.6 s | 98.61% | 98.60% | 0.999926 | 7.83 ms | 15.58 MiB |

ResNet-18 misclassified one scratch as inclusion at 90.82% confidence. The
CNN was nearly as accurate and consumed far less checkpoint storage.
Internal validation had zero ResNet-18 errors, so temperature scaling and
abstention fitting were skipped. Held-out raw expected calibration error was
0.003095 and multiclass Brier score was 0.004994. Class metrics, confusion
counts, confidence intervals and costs appear in the evaluation report.
[Held-out evaluation](held_out_evaluation.md)

## Explainability and robustness

Grad-CAM differentiates a selected logit at the last ResNet-18 convolution.
Spatially averaged gradients weight the activations, and ReLU preserves
positive attribution. Maps are resized and normalized before display.
All seven deterministic examples changed when the target changed and when
the final convolution and head were reset in a separate model.

Separate frozen experiments applied three settings each of Gaussian noise,
blur, brightness, contrast and JPEG recompression. At the strongest tested
severity, macro F1 dropped 51.23, 67.71, 52.25, 69.96 and 57.80 percentage
points, respectively. The live playground demonstrates the same kinds of
perturbations on a user-selected image.

## Application, software and hardware

Streamlit routes seven local pages for overview, single and batch inspection,
model analytics, explainability, robustness and dataset exploration. The
quality panel reports brightness, contrast and Laplacian variance with
training-only 1st–99th percentile reference intervals. File counts, bytes,
decoded dimensions, format and frame count are bounded. An invalid file can
be skipped independently in a batch. CSV export escapes spreadsheet formula
prefixes. Cached checkpoint access serializes inference and Grad-CAM for each
model and device.

The workstation uses an Intel Core i7-13620H, approximately 24 GB RAM and an
8 GB NVIDIA RTX 5050 Laptop GPU. Software is Python 3.12.16, uv 0.13.10,
PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and Streamlit 1.67.0.
CPU inference and CPU Grad-CAM remain available without GPU access.

## Final audit and verification

The audit repeated archive and member checksum checks, regenerated the source
and Task 03 manifests, verified exact and reflected duplicates, checked class
order and matched checkpoint and selection hashes. It reviewed all training
loader call sites, normalization and augmentation, checkpoint selection, the
Grad-CAM target path, quality indicators, perturbations and upload handling.
Fresh CUDA validation inference reproduced the saved selected epoch metrics.
All frozen held-out score rows align with the test manifest. Accuracy, macro
F1, other classification and probability metrics, confusion counts and
bootstrap intervals were recomputed from saved scores. Robustness differences
match their clean baseline. Saved latency was verified as an artifact value
because repeat timing is hardware- and load-dependent.

A separate CUDA replay reproduced all 1,080 held-out predictions and all 15
perturbation results in a scratch directory. A new Python 3.12.16 environment
installed the full lock, passed `uv pip check`, and kept the CUDA wheel
versions. All 11 notebook code cells executed under a local Jupyter kernel.
The execution copy remained outside the repository, and the source notebook
still has empty outputs and execution counts. No training was repeated.
All 35 tests passed in the clean environment. Real single-image and batch
classification and Grad-CAM passed on CPU and CUDA. The local Streamlit
server passed startup and health checks. AppTest covered missing artifacts
and CSV export.

The dependency audit found 23 advisories in the original 84-package lock.
The CUDA index is now explicit and the affected network dependencies were
updated without changing the torch or torchvision versions. Retained
foundation packages `grad-cam` and `seaborn` are optional for the current
implementation paths, which use native PyTorch Grad-CAM and Matplotlib.
The application binds to loopback and loads trusted local state dicts via
`weights_only=True`. It does not compile uploaded code or accept uploaded
checkpoints.

### Residual dependency advisories

The revised lock has three reported advisories. PyTorch 2.11.0+cu128 carries
CVE-2025-3000 in `torch.jit.script`, which the project does not invoke.
PyTorch also constrains setuptools below 82. The resolved setuptools 81.0.0
has advisories for macOS source archive construction and legacy Windows wheel
installation. The tested workflow uses Linux and uv. A broader deployment
would require a separate dependency upgrade and compatibility review.
[PyTorch advisory](https://nvd.nist.gov/vuln/detail/CVE-2025-3000) ·
[setuptools macOS advisory](https://nvd.nist.gov/vuln/detail/CVE-2026-59890) ·
[setuptools Windows advisory](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w)

## Limitations, future scope and conclusion

The dataset represents six defect categories and has no verified healthy
class. Missing coil and production-run IDs limit leakage detection beyond
observable image similarities. The bootstrap intervals condition on this
balanced benchmark. Softmax scores can remain high for mistakes. Grad-CAM
offers coarse attribution. Synthetic perturbations do not establish real-world
industrial reliability.

A follow-on study should collect healthy controls and independently labeled
line data, split by production run, assess acquisition and illumination drift,
and seek enough validation errors to estimate calibration and abstention.
SentinelVision provides a reproducible comparison, a fast compact baseline
and a documented route from dataset verification to explainable local inference.

## References

- Song, K. and Yan, Y. NEU surface defect database and associated publications. [Northeastern University](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/)
- Dixit, K. NEU Surface Defect Database, version 1. [Kaggle release](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)
- He, K. et al. Deep Residual Learning for Image Recognition, CVPR 2016. [Paper](https://arxiv.org/abs/1512.03385)
- Tan, M. and Le, Q. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks, ICML 2019. [Paper](https://proceedings.mlr.press/v97/tan19a.html)
- Selvaraju, R. R. et al. Grad-CAM: Visual Explanations From Deep Networks via Gradient-Based Localization, ICCV 2017. [Paper](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
- Guo, C. et al. On Calibration of Modern Neural Networks, ICML 2017. [Paper](https://proceedings.mlr.press/v70/guo17a)
