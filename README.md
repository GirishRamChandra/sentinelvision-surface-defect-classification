# SentinelVision

**Intelligent Industrial Surface Defect Classification and Explainable Visual Inspection**

Surface defects can look alike when texture or illumination changes. SentinelVision
compares three deep learning architectures on the same steel surface benchmark
and makes their predictions inspectable in a local Streamlit dashboard.

The project classifies six NEU defect categories, compares compact and pretrained
models, explains predictions with Grad-CAM, and measures sensitivity to controlled
image degradation. Batch inference, ranked softmax scores, quality diagnostics,
interactive benchmark charts, and CSV export support the inspection workflow.

**Stack** · Python 3.12.16, uv, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128,
scikit-learn, pandas, Pillow, OpenCV, Matplotlib, Plotly, Streamlit and pytest.

## System architecture

```mermaid
flowchart LR
    A[Assigned Kaggle NEU-DET archive] --> B[Checksum and image audit]
    B --> C[Group-aware partition manifests]
    C --> D[Train and internal validation]
    C --> E[Held-out test]
    D --> F[CNN, ResNet-18, EfficientNet-B0]
    F --> G[Frozen best checkpoints]
    G --> H[Held-out evaluation]
    E --> H
    G --> I[Reusable inference and Grad-CAM]
    H --> J[Saved benchmark artifacts]
    I --> K[Streamlit inspection dashboard]
    J --> K
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/sentinelvision/` | Reusable data, models, training, evaluation, explanations and inference |
| `data/` | Local datasets and split manifests |
| `notebooks/` | Exploratory analysis and experiment inspection |
| `models/` | Local checkpoints and model exports |
| `results/` | Generated metrics, plots and Grad-CAM outputs |
| `reports/` | Authored experiment reports |
| `tests/` | Automated tests |

Use configurable batch and image sizes and validate memory use against the
target RTX 5050 Laptop GPU with 8 GB VRAM.

## Environment setup

Use uv 0.13.10 or later and Python 3.12.16 through uv. The project resolves
PyTorch and torchvision from the existing CUDA 12.8 wheel index.

```bash
uv python install 3.12.16
uv sync --locked --python 3.12.16
```

Verify CUDA on a host that exposes the NVIDIA GPU to the process:

```bash
uv run --locked python - <<'PY'
import torch
import torchvision

print(torch.__version__, torchvision.__version__, torch.version.cuda)
assert torch.cuda.is_available(), "CUDA device is unavailable"
matrix = torch.ones((128, 128), device="cuda")
product = matrix @ matrix
torch.cuda.synchronize()
assert product[0, 0].item() == 128
print(torch.cuda.get_device_name(), product.device, product.sum().item())
PY
```

## Dataset acquisition and audit

The assigned 1,800-image Kaggle release was uploaded by Kaustubh Dixit.
Kechen Song and Yunhui Yan created the upstream Northeastern University
benchmark. Kaggle lists the redistribution license as **Unknown**.
[Assigned release](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) ·
[Original benchmark](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/)

Run from the repository root after syncing the environment:

```bash
uv run --locked python -m sentinelvision.acquire
uv run --locked python -m sentinelvision.validate
uv run --locked python -m sentinelvision.eda
uv run --locked python -m pytest -q
```

The acquisition command targets dataset version 1 and preserves the archive
and extracted originals under `data/neu/`. If Kaggle requires sign-in, open the
[assigned listing](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database),
sign in, select version 1, and download the ZIP without extracting it. Run
`uv run --locked python -m sentinelvision.acquire --archive /path/to/download.zip`.
The JSON provenance includes the archive checksum and SHA-256 for every
extracted file. [Dataset provenance and audit findings](reports/neu_dataset.md)

The Task 02 audit preserves the supplied training and validation folders.
It keeps 1,439 supplied training and 360 supplied validation images and marks
one near-duplicate training image as excluded. Task 03 later reserves the
supplied validation folder as test. The source manifests, validation summaries,
and PNG and PDF figures are under `results/neu/`.

## Preprocessing and loading

```python
from pathlib import Path

from sentinelvision.dataset import make_loader

loader = make_loader(
    Path("data/neu/original/NEU-DET"),
    Path("results/neu/manifest.csv"),
    "train",
    channels=1,
    image_size=200,
    batch_size=32,
    workers=2,
    pin_memory=True,
)
images, labels = next(iter(loader))
```

Use `channels=1` for grayscale tensors in [0, 1] or `channels=3` for replicated
grayscale with ImageNet normalization. Training applies horizontal and vertical
flips, which preserve the full field and defect morphology. Validation and test
transforms are deterministic. Use `pin_memory=True` for CUDA transfers and
`workers=0` for single-process debugging. Set the PyTorch seed before iterating
for reproducible augmentations when using `workers=0`.

## Task 03 partitions

The Task 02 manifests remain in `results/neu/`. Task 03 reserves the 360
supplied validation images as the independent test partition and leaves the
previously excluded near-duplicate out. The 1,439 eligible supplied training
images are split by related-image group using class stratification and seed
42. The result is 1,150 training images and 289 internal validation images.
The partition command checks disjoint group IDs, file hashes, and decoded
pixel hashes across all three partitions using the existing audit metadata.
Only training and internal validation images are loaded during model
development. See `results/task03/splits/counts.csv` for the class counts.

## Task 03 training

| Architecture | Inputs | Initialization and training phases |
| --- | --- | --- |
| Custom CNN | One grayscale channel | Four convolution, batch normalization, ReLU and max pooling blocks (16, 32, 64, 128 channels), then global adaptive average pooling, dropout (0.3) and a six-logit linear layer. All parameters train from scratch. |
| ResNet-18 | Three ImageNet-normalized channels | `ResNet18_Weights.IMAGENET1K_V1`, six-logit linear head, head-only warm-up, then full fine-tuning. |
| EfficientNet-B0 | Three ImageNet-normalized channels | `EfficientNet_B0_Weights.IMAGENET1K_V1`, original classifier dropout and a six-logit linear head, head-only warm-up, then full fine-tuning. |

The training command requires a CUDA-accessible PyTorch environment. The target
device is the RTX 5050 Laptop GPU with 8 GB VRAM. Initial settings are 224 × 224
inputs, batch size 32, two loader workers, seed 42, AdamW with weight decay
0.01, cross-entropy, and FP16 autocast with gradient scaling. The custom CNN
starts at 0.001. Transfer learning uses two frozen-backbone epochs at 0.001
for the head, then starts full fine-tuning at 0.0001. The full-training phase
uses cosine decay to 10% of its initial learning rate. Training runs up to 30
epochs and stops after seven full-training epochs without improvement in the
best internal validation macro F1.

Each checkpoint uses the highest internal validation macro F1, with the earliest
epoch winning an exact tie. Across architectures, exact ties follow the table
order. Histories and summaries record epoch times and allocated and reserved
memory from the PyTorch CUDA allocator. Total training time sums measured
train and validation epochs, excluding initial setup, downloads, checkpoint I/O
and plotting.

To regenerate from the audited data on a CUDA host:

```bash
export TORCH_HOME="$PWD/models/pretrained"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv run --locked python -m sentinelvision.partitions

for architecture in cnn resnet18 efficientnet_b0; do
  uv run --locked python -m sentinelvision.train "$architecture" --smoke \
    --output results/task03/smoke --checkpoints models/task03/smoke
done
for architecture in cnn resnet18 efficientnet_b0; do
  uv run --locked python -m sentinelvision.train "$architecture"
done
uv run --locked python -m sentinelvision.training_report
uv run --locked python -m pytest -q
```

The first transfer-model run downloads the official weights to the ignored
`TORCH_HOME` directory. Download errors stop the run. Each model saves
`best.pt` and a resumable `latest.pt` in `models/task03/<architecture>/`.
Use `--resume` with the same configuration and manifest to continue a run
from its latest completed epoch. For a fresh run with existing checkpoints, use
new `--output` and `--checkpoints` directories. See `--help` for configurable
batch size, image size, workers, learning rates and epoch limits.

### Recorded run

The Task 03 run selected ResNet-18 at epoch 4. It tied EfficientNet-B0 at
1.0000 internal validation macro F1 and won by the fixed architecture order.
The held-out test images were not evaluated. See
[the comparison CSV](results/task03/comparison.csv) and
[selection record](results/task03/selection.json) for the measured results.
The selected checkpoint is `models/task03/resnet18/best.pt`.

## Task 04 held-out evaluation and inference

Run the integrity audit, frozen checkpoint inference, Grad-CAM, and robustness
sweep on a CUDA-accessible host, then render the figures:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv run --locked python -m sentinelvision.evaluate --device cuda
uv run --locked python -m sentinelvision.evaluation_report
uv run --locked python -m pytest -q
```

The evaluation command audits the Task 03 artifacts before running test
inference. Results and derived images are saved under the ignored
`results/task04/` directory. Held-out accuracy was 99.44% for the custom CNN,
99.72% for ResNet-18, and 98.61% for EfficientNet-B0. ResNet-18 remains the selected model.
It classified 359 of 360 images correctly. The audit, metrics,
calibration limitations, Grad-CAM method and stress tests are documented in
[the technical report](reports/held_out_evaluation.md).

Use the same selected checkpoint for single-image or batch prediction:

```python
from pathlib import Path
from sentinelvision.inference import Predictor

predictor = Predictor(Path("models/task03/resnet18/best.pt"), device="cpu")
prediction = predictor.predict(Path("sample.jpg"), top_k=3, explain=True)
batch = predictor.predict_batch([Path("sample.jpg"), Path("another.jpg")])
```

The interface accepts image paths, bytes and Pillow images. Grad-CAM uses the
predicted class by default and accepts a zero-based target index. The source
size is retained in the output heatmap and overlay. Use `device="cuda"` on a
CUDA host. Optional `ValidationAbstention.fit` accepts internal validation
scores and a target coverage. Task 04 did not fit an abstention threshold or
temperature because internal validation had zero errors.

## Task 05 local dashboard

From the repository root, sync and launch Streamlit:

```bash
uv sync --locked --python 3.12.16
uv run --locked streamlit run streamlit_app.py --server.port 8501
```

Open [the local dashboard](http://127.0.0.1:8501). The server binds to loopback.
The sidebar defaults to **Auto**, which uses CUDA when PyTorch can access a GPU
and otherwise runs on CPU. Select **CPU** to force CPU use. On the RTX 5050 the
dashboard processes inference batches of up to eight and caches trusted local
checkpoints per architecture and device.

| Page | What it provides |
| --- | --- |
| Overview | Saved held-out benchmark, model comparison, partition counts, and methodology |
| Surface Inspection | Uploads or labeled examples, model selection, ranked scores, live timing, image quality, and ResNet-18 Grad-CAM |
| Batch Inspection | Bounded multi-image uploads, progress, individual validation, filtering, previews, and CSV export |
| Model Analytics | Held-out comparisons, confusion matrices, ROC, per-class metrics, bootstrap intervals, and calibration plots |
| Explainability | All six classes and the misclassified scratch, with target and opacity controls |
| Robustness | Frozen severity sweeps and a separate live perturbation playground |
| Dataset Explorer | Provenance, class and partition counts, image statistics, EDA figures, and local examples |

`streamlit_app.py` is the entry point. The `sentinelvision.dashboard` package
separates routing, artifact access, inspection, analytics, and dataset views.
It calls the existing checkpoint-backed inference, Grad-CAM, and perturbation
modules. The dashboard loads only repository-local model checkpoints.

For a fresh workspace, run the dataset acquisition and audit commands above,
then the Task 03 partition and training commands to regenerate checkpoints.
Run Task 04 evaluation to regenerate the saved benchmark and explanation
artifacts. Upload-based inference needs a checkpoint. Local examples and
training-reference diagnostics also need the dataset. The charts and analytics
read the saved artifacts and preserve the original selected architecture.

Diagnostics use the Task 03 training partition's 1st–99th percentile intervals
for image dimensions, grayscale brightness, grayscale intensity standard
deviation, and the variance of the grayscale Laplacian. Values outside that
range produce information only. A 200 × 200 training set naturally flags any
different source size. The tool accepts single-frame PNG and JPEG images up to
12 MiB and 12 megapixels. The batch page allows up to 48 files and 60 MiB in
total, with controls to lower those bounds. Uploads remain in the live session
without disk persistence.

Saved GPU latency measures warmed-up forward passes. The single-image live
timer includes preprocessing, transfer and scoring. Held-out scores apply to
this dataset and the six known defect labels. There is no verified clean class,
and softmax, image quality diagnostics, Grad-CAM and synthetic robustness
results do not establish production reliability. Raw images and derived
visualizations remain local because the dataset redistribution license is Unknown.

## Frozen model comparison

All rows use the same 360-image held-out test partition. Latency is the median
synchronized CUDA batch-one forward time on the RTX 5050. Internal validation
selected the ResNet-18 checkpoint before test inference.

| Model | Parameters | Correct | Accuracy | Macro F1 | Macro OvR AUC | Median GPU latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 98,166 | 358/360 | 99.44% | 99.44% | 0.999741 | 0.48 ms |
| ResNet-18 | 11,179,590 | 359/360 | 99.72% | 99.72% | 0.999963 | 2.03 ms |
| EfficientNet-B0 | 4,015,234 | 355/360 | 98.61% | 98.60% | 0.999926 | 7.83 ms |

Grad-CAM uses gradients of a target logit at the final ResNet-18 convolution
to weight spatial activation maps. Seven held-out examples were checked
against alternate targets and a separately randomized model. The one clean
test error was a scratch predicted as inclusion.

The largest measured macro F1 drops were **69.96 percentage points** under
strong contrast reduction and **67.71 points** under strong blur. The benchmark
also includes Gaussian noise, brightness reduction, and JPEG compression.
[Evaluation methods and results](reports/held_out_evaluation.md)

## Notebook and submission materials

Regenerate the local artifacts above, then open the output-free workflow
notebook using an optional Jupyter environment:

```bash
uv run --locked --with jupyterlab jupyter lab notebooks/sentinelvision_workflow.ipynb
```

The workflow reads the frozen results and runs a live example without replacing
the original artifacts. Clear notebook outputs before publishing. Some cells
display local dataset-derived images.

- [Workflow notebook](notebooks/sentinelvision_workflow.ipynb)
- [Technical implementation report](reports/technical-implementation.md)
- [Four-minute demo](reports/demo-script.md)
- [Viva guide](reports/viva-guide.md)
- [Submission checklist](reports/submission-checklist.md)

## Limits and future work

The dataset has six defect categories and no verified healthy class. Unknown
acquisition relationships may remain because production-run and coil identifiers
are unavailable. The strongest next study would evaluate healthy controls and
independent steel lines, with splits by coil or production run. Larger validation
sets with observed errors would also support calibration and abstention studies.
Grad-CAM is coarse attribution, and synthetic stress tests do not establish
production reliability.

The dashboard is configured for loopback use. The lock preserves the CUDA
environment used for the experiments, which carries known dependency advisories.
Review the residual risks before exposing the application beyond loopback.
[Technical audit and dependency notes](reports/technical-implementation.md)
