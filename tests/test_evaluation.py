import numpy as np
from PIL import Image
import pytest
import torch

from sentinelvision.eval_metrics import bootstrap, calibration, coverage_curve, probability_metrics
from sentinelvision.gradcam import explain_image
from sentinelvision.inference import Predictor, ValidationAbstention, open_image
from sentinelvision.networks import build_model
from sentinelvision.robustness import SEVERITIES, perturb
from sentinelvision.validate import CLASSES


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("checkpoint") / "best.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        state = build_model("resnet18", pretrained=False).state_dict()
    metadata = {"architecture": "resnet18", "classes": list(CLASSES), "config": {"image_size": 64}}
    torch.save({"model": state, "metadata": metadata}, path)
    return path


def test_checkpoint_and_class_mapping(checkpoint, tmp_path):
    predictor = Predictor(checkpoint)
    assert predictor.metadata["classes"] == list(CLASSES)
    assert predictor.parameters == 11_179_590
    invalid = torch.load(checkpoint, weights_only=True)
    invalid["metadata"]["classes"].reverse()
    path = tmp_path / "invalid.pt"
    torch.save(invalid, path)
    with pytest.raises(ValueError, match="class order"):
        Predictor(path)


def test_single_and_batch_prediction(checkpoint):
    predictor = Predictor(checkpoint)
    images = [Image.new("L", (30, 42), 115), Image.new("RGB", (42, 30), (120, 65, 200))]
    threshold = ValidationAbstention.fit([0.25, 0.9, 1.0], 1 / 3)
    results = predictor.predict_batch(images, top_k=6, batch_size=1, abstention=threshold)
    assert len(results) == 2
    single = predictor.predict(images[0], top_k=6, abstention=threshold)
    assert single == results[0]
    for result in results:
        assert result.abstained
        assert result.label == result.top_scores[0].label
        assert result.confidence == result.top_scores[0].score
        assert {entry.label for entry in result.top_scores} == set(CLASSES)
        assert sum(entry.score for entry in result.top_scores) == pytest.approx(1)
        assert list(result.top_scores) == sorted(result.top_scores, key=lambda entry: -entry.score)
    with pytest.raises(ValueError, match="top-k"):
        predictor.predict_batch(images, top_k=7)


def test_invalid_image_handling(tmp_path):
    for value in (b"invalid", tmp_path / "missing.jpg", 17):
        with pytest.raises(ValueError):
            open_image(value)
    with pytest.raises(ValueError, match="million"):
        open_image(Image.new("L", (0, 4)))


def test_gradcam_dimensions_target_and_zero_map(checkpoint):
    predictor = Predictor(checkpoint)
    pixels = np.random.default_rng(42).integers(0, 256, size=(41, 29), dtype=np.uint8)
    image = Image.fromarray(pixels)
    original = predictor.model.fc.weight.detach().clone()
    maps = [explain_image(predictor, image, target=index, alpha=0) for index in range(6)]
    for index, item in enumerate(maps):
        assert item.target == CLASSES[index]
        assert item.heatmap.shape == pixels.shape
        assert np.isfinite(item.heatmap).all()
        assert 0 <= item.heatmap.min() <= item.heatmap.max() <= 1
        assert item.overlay.size == image.size
        np.testing.assert_array_equal(np.asarray(item.overlay)[..., 0], pixels)
    assert any(not np.array_equal(maps[0].heatmap, item.heatmap) for item in maps[1:])
    torch.testing.assert_close(original, predictor.model.fc.weight)
    assert all(parameter.grad is None for parameter in predictor.model.parameters())
    with pytest.raises(ValueError, match="class index"):
        explain_image(predictor, image, target=6)
    with torch.no_grad():
        predictor.model.fc.weight.zero_()
    assert not explain_image(predictor, image).heatmap.any()


def test_classification_and_bootstrap():
    actual = np.arange(6).repeat(2)
    probabilities = np.eye(6)[actual] * 0.9 + 0.1 / 6
    values = probability_metrics(actual, probabilities)
    for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "roc_auc_macro_ovr"):
        assert values[metric] == 1
    assert values["log_loss"] == pytest.approx(-np.log(0.9 + 0.1 / 6))
    first = bootstrap(actual, actual, repeats=100)
    assert first == bootstrap(actual, actual, repeats=100)
    assert first["accuracy_95_ci"] == first["macro_f1_95_ci"] == [1, 1]


def test_calibration_math_and_tied_coverage():
    actual = np.array([0, 1, 0])
    scores = np.array([[0.75, 0.25, 0, 0, 0, 0], [0.75, 0.25, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]])
    summary, bins = calibration(actual, scores, bins=4)
    assert summary["ece"] == pytest.approx(1 / 6)
    assert summary["brier"] == pytest.approx((0.125 + 1.125) / 3)
    assert summary["incorrect"] == 1
    assert bins[-1]["count"] == 3
    curve = coverage_curve(actual, scores)
    np.testing.assert_allclose(curve["coverage"], [1 / 3, 1])
    np.testing.assert_allclose(curve["accuracy"], [1, 2 / 3])


@pytest.mark.parametrize("kind", SEVERITIES)
def test_perturbations_are_deterministic_and_preserve_dimensions(kind):
    source = np.random.default_rng(13).integers(0, 256, size=(29, 31), dtype=np.uint8)
    image = Image.fromarray(source)
    severity = SEVERITIES[kind][-1]
    first = perturb(image, kind, severity, seed=100)
    assert first.size == image.size and first.mode == "RGB"
    np.testing.assert_array_equal(first, perturb(image, kind, severity, seed=100))
    assert not np.array_equal(np.asarray(first)[..., 0], source)
    if kind == "noise":
        assert not np.array_equal(first, perturb(image, kind, severity, seed=101))
