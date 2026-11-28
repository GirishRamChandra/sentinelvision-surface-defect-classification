import csv

import pandas as pd
from PIL import Image
import pytest
import torch

from sentinelvision.dataset import IMAGENET_MEAN, IMAGENET_STD, NEUDataset, build_transform, make_loader
from sentinelvision.validate import CLASSES, CLASS_TO_INDEX, inspect_images, make_manifest


@pytest.fixture
def sample_manifest(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (12, 12), (128, 128, 128)).save(path)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "label", "class_index", "split"])
        writer.writerows([["sample.png", "scratches", 5, split] for split in ("train", "validation")])
    return tmp_path, manifest


def test_load_image_and_map_class(sample_manifest):
    assert CLASS_TO_INDEX == {
        "crazing": 0, "inclusion": 1, "patches": 2, "pitted_surface": 3,
        "rolled-in_scale": 4, "scratches": 5,
    }
    dataset = NEUDataset(*sample_manifest, "validation", image_size=8)
    image, label = dataset[0]
    assert image.shape == (1, 8, 8)
    assert label == 5
    torch.testing.assert_close(image, torch.full_like(image, 128 / 255))
    with pytest.raises(ValueError, match="No images"):
        NEUDataset(*sample_manifest, "test")


def test_reject_wrong_class_mapping(sample_manifest):
    root, manifest = sample_manifest
    manifest.write_text(manifest.read_text().replace("scratches,5", "scratches,4"))
    with pytest.raises(ValueError, match="Inconsistent class mapping"):
        NEUDataset(root, manifest, "train")


def test_eval_transform_is_deterministic_and_normalized(sample_manifest):
    dataset = NEUDataset(*sample_manifest, "validation", image_size=8, channels=3)
    first, _ = dataset[0]
    second, _ = dataset[0]
    assert first.shape == (3, 8, 8)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    expected = [(128 / 255 - mean) / std for mean, std in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)]
    torch.testing.assert_close(first[:, 0, 0], torch.tensor(expected))


def test_training_augmentations_only_reflect():
    image = Image.new("L", (3, 3))
    image.putpixel((0, 0), 255)
    evaluation = build_transform(3, 1, training=False)(image)
    train = build_transform(3, 1, training=True)
    generator_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(42)
        locations = {tuple(train(image)[0].nonzero()[0].tolist()) for _ in range(24)}
    finally:
        torch.random.set_rng_state(generator_state)
    assert locations == {(0, 0), (0, 2), (2, 0), (2, 2)}
    assert evaluation[0, 0, 0].item() == 1


@pytest.mark.parametrize("channels", [1, 3])
def test_loader_batch_dimensions(sample_manifest, channels):
    loader = make_loader(*sample_manifest, "train", image_size=16, channels=channels, batch_size=2, workers=0)
    images, targets = next(iter(loader))
    assert images.shape == (1, channels, 16, 16)
    assert targets.shape == (1,)
    assert targets.dtype == torch.int64


def test_supplied_split_excludes_linked_training_images():
    images = pd.DataFrame({
        "path": ["a", "b", "c", "d"],
        "label": ["patches"] * 4,
        "class_index": [2] * 4,
        "source_partition": ["train", "train", "validation", "train"],
    })
    pairs = pd.DataFrame({"first": ["a", "b"], "second": ["b", "c"]})
    manifest = make_manifest(images, pairs)
    assert list(manifest.split) == ["excluded", "excluded", "validation", "train"]
    assert manifest.loc[:2, "group"].nunique() == 1
    assert manifest.loc[:1, "exclusion_reason"].ne("").all()


def test_stratified_fallback_is_reproducible_and_grouped():
    rows = [(f"{label}_{i}", label, CLASS_TO_INDEX[label], "") for label in CLASSES for i in range(21)]
    images = pd.DataFrame(rows, columns=["path", "label", "class_index", "source_partition"])
    pairs = pd.DataFrame([(f"{label}_0", f"{label}_20") for label in CLASSES], columns=["first", "second"])
    first = make_manifest(images, pairs)
    pd.testing.assert_frame_equal(first, make_manifest(images, pairs))
    assert first.groupby("group").split.nunique().max() == 1
    counts = first.drop_duplicates("group").groupby(["split", "label"]).size()
    assert set(counts["train"]) == {14}
    assert set(counts["validation"]) == {3}
    assert set(counts["test"]) == {3}


def test_audit_flags_corruption_and_invalid_class(tmp_path):
    for label in ("patches", "unknown"):
        folder = tmp_path / "images" / label
        folder.mkdir(parents=True)
        (folder / f"{label}_1.jpg").write_bytes(b"invalid")
    images, _, _, issues = inspect_images(tmp_path)
    assert images.empty
    assert len(issues) == 2
    assert any(item["problem"].startswith("image decode failed") for item in issues)
    assert any(item["problem"] == "invalid classification label" for item in issues)
