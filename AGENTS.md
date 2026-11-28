# SentinelVision project instructions

SentinelVision classifies industrial surface defects. Compare a custom CNN,
ResNet-18 and EfficientNet-B0 on the same splits. Provide Grad-CAM overlays and
evaluate with accuracy, macro F1, per-class precision, recall and F1, and a
confusion matrix. The planned Streamlit app supports single and batch inference.

## Architecture and coding

- Keep reusable data loading, preprocessing, model definitions, training,
  evaluation and inference in `src/sentinelvision/`. Keep notebooks exploratory
  and use pytest for regression tests in `tests/`.
- Store datasets in `data/`, checkpoints in `models/`, generated metrics and
  plots in `results/`, and authored reports in `reports/`.
- Use readable, typed public functions and explicit configuration. Share
  inference preprocessing and class mappings between evaluation and the app.
- Target the RTX 5050 Laptop GPU with 8 GB VRAM. Use configurable image and
  batch sizes, enable mixed precision when appropriate, and verify peak VRAM
  usage. Support CPU inference where practical.

## Reproducibility

- Use the existing uv environment, CUDA 12.8 PyTorch index and committed
  `uv.lock`. Record the exact Python, PyTorch, CUDA and GPU versions per run.
- Confirm the official assigned dataset before downloading data or implementing
  dataset-specific code. Record its version, provenance, class map and split
  manifest. Keep related samples together if grouping metadata is available.
- Seed Python, NumPy and PyTorch. Record determinism settings, preprocessing,
  hyperparameters and checkpoint provenance. Tune on validation data and
  reserve the test split for final evaluation.
- Keep datasets, checkpoints, generated outputs and secrets out of Git.
  Report measured results with their run configuration.
