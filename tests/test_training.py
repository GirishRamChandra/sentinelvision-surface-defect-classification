import pandas as pd
import pytest
import torch

from sentinelvision.networks import ARCHITECTURES, build_model, parameter_counts, set_training_phase
from sentinelvision.partitions import training_partitions
from sentinelvision.train import load_checkpoint, metrics, save_checkpoint
from sentinelvision.validate import CLASSES


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_model_forward(name):
    model = build_model(name, pretrained=False).eval()
    channels = 1 if name == "cnn" else 3
    with torch.inference_mode():
        output = model(torch.zeros(2, channels, 64, 64))
    assert output.shape == (2, 6)
    assert bool(torch.isfinite(output).all())


@pytest.mark.parametrize(("name", "head_count"), [("resnet18", 3078), ("efficientnet_b0", 7686)])
def test_transfer_warmup_freezes_backbone(name, head_count):
    model = build_model(name, pretrained=False)
    set_training_phase(model, name, True)
    assert not model.training
    assert parameter_counts(model)["trainable"] == head_count
    assert (model.fc if name == "resnet18" else model.classifier).training
    set_training_phase(model, name, False)
    assert model.training
    counts = parameter_counts(model)
    assert counts["trainable"] == counts["parameters"]


def test_checkpoint_load_restores_exact_weights(tmp_path):
    model = build_model("cnn")
    checkpoint = tmp_path / "model.pt"
    save_checkpoint({"model": model.state_dict(), "epoch": 3}, checkpoint)
    loaded = build_model("cnn")
    assert load_checkpoint(checkpoint, loaded)["epoch"] == 3
    for original, restored in zip(model.state_dict().values(), loaded.state_dict().values(), strict=True):
        torch.testing.assert_close(original, restored, rtol=0, atol=0)


def test_macro_metrics_cover_all_classes():
    matrix = torch.zeros(6, 6, dtype=torch.int64)
    matrix[0, :2] = torch.tensor([2, 1])
    matrix[1, :2] = torch.tensor([0, 1])
    matrix[2:, 2:] = torch.eye(4, dtype=torch.int64)
    assert metrics(matrix) == pytest.approx({
        "accuracy": 7 / 8,
        "macro_precision": (1 + 1 / 2 + 4) / 6,
        "macro_recall": (2 / 3 + 1 + 4) / 6,
        "macro_f1": (4 / 5 + 2 / 3 + 4) / 6,
    })


def test_new_partitions_keep_source_holdout_and_groups():
    rows = [(f"{label}_{i}", label, f"{label}_{min(i, 8)}", "train" if i < 10 else "validation")
            for label in CLASSES for i in range(11)]
    rows = [(path, label, path if split == "validation" else group, split)
            for path, label, group, split in rows]
    rows.append(("excluded_file", CLASSES[0], f"{CLASSES[0]}_10", "excluded"))
    source = pd.DataFrame(rows, columns=["path", "label", "group", "split"])
    first = training_partitions(source)
    pd.testing.assert_frame_equal(first, training_partitions(source))
    assert set(first[first.split.eq("test")].path) == set(source[source.split.eq("validation")].path)
    assert first[first.split.ne("excluded")].groupby("group").split.nunique().max() == 1
    assert first[first.split.eq("validation")].label.nunique() == 6
    assert first.loc[first.path.eq("excluded_file"), "split"].item() == "excluded"
