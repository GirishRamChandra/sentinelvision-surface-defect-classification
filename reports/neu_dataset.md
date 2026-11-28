# NEU surface defect dataset audit

The assigned Kaggle release is version 1, dataset ID 819567, uploaded by Kaustubh
Dixit on 2020-08-06 UTC. Kaggle reports the license as **Unknown**. The public API
download succeeded without credentials. The version-pinned endpoint returned
the same bytes as the initial download.
[Assigned Kaggle release](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)
· [Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/kaustubhdikshit/neu-surface-defect-database)

The ZIP is 27,720,680 bytes with SHA-256
`2ccaff85d88567c52708c2f9dc4dec10cff8650749df2984f03b38716998460f`.
The original archive and extracted files are under `data/neu/`. The local
`data/neu/provenance.json` records SHA-256 for all 3,600 extracted files.

## Inventory

```text
NEU-DET/
  train/
    annotations/          1,439 XML files
    images/<class>/       1,440 JPEG files
  validation/
    annotations/            361 XML files
    images/<class>/         360 JPEG files
```

| Class | Source train | Source validation | Eligible train | Total source |
| --- | ---: | ---: | ---: | ---: |
| Crazing | 240 | 60 | 240 | 300 |
| Inclusion | 240 | 60 | 239 | 300 |
| Patches | 240 | 60 | 240 | 300 |
| Pitted surface | 240 | 60 | 240 | 300 |
| Rolled-in scale | 240 | 60 | 240 | 300 |
| Scratches | 240 | 60 | 240 | 300 |
| **Total** | **1,440** | **360** | **1,439** | **1,800** |

All 1,800 images decoded successfully and have valid folder labels consistent
with their filenames. All are 200 × 200 RGB JPEGs with three identical decoded
channels, so they match the original NEU benchmark's grayscale content,
resolution, class counts, and total image count. The Kaggle packaging includes
the detection XML files and the train and validation directories.
[Original NEU benchmark description](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/)

The detection XML for `crazing_240` is in validation while its image is in train.
Another 123 XML files include valid object labels in addition to their image's
folder class. The classification manifests use the image folder labels.

## Duplicate review and split policy

- `patches_101.jpg` and `patches_105.jpg` are byte-identical. Both are in the
  supplied training partition and share a manifest group.
- `inclusion_227.jpg` (train) and `inclusion_252.jpg` (validation) have aligned
  grayscale correlation of 0.984. Their images show strong background
  similarity alongside distinct localized marks. The manifest conservatively
  excludes the training image and retains the validation image.
- The near-duplicate screen compared all image pairs using centered 32 × 32
  grayscale thumbnails at a correlation threshold of 0.95, then checked
  candidates at full resolution with a threshold of 0.98. The screen targets
  aligned images and can miss crops, shifts and rotations. Acquisition group
  identifiers are unavailable in this archive.
- The manifest preserves the supplied partitions for all eligible images.
  There is no independent test split. The seed-42, 70:15:15 stratified fallback
  is reserved for sources without supplied partitions and splits by group.

## Image statistics

Across classes, mean per-image brightness was highest for pitted surface
(176.67) and lowest for scratches (95.15). Mean per-image contrast, measured as
the standard deviation of grayscale pixels, was highest for patches (54.22)
and lowest for inclusion (13.02). Both measures use the 8-bit intensity scale.
The full image inventory, histograms, descriptive summaries, split manifests
and five paired PNG and PDF figures are under `results/neu/`.
