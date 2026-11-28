from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from sentinelvision.dashboard import data
from sentinelvision.dashboard.app import PAGES

ENTRY = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def app(page="Overview"):
    test = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    if page != "Overview":
        test.radio[0].set_value(page).run()
    return test


def widget(items, label):
    return next(item for item in items if item.label == label)


def assert_rendered(view, title):
    assert view.main.title[0].value == title
    assert not view.exception
    assert not view.error


@pytest.fixture
def image_bytes():
    with BytesIO() as stream:
        Image.new("L", (48, 32), 140).save(stream, format="PNG")
        return stream.getvalue()


def test_navigation_and_startup():
    view = app()
    assert_rendered(view, "SentinelVision")
    if data.EVAL.joinpath("comparison.csv").exists():
        assert "Accuracy" in {item.label for item in view.metric}
    for page in list(PAGES)[1:]:
        widget(view.sidebar.radio, "Navigation").set_value(page).run()
        assert_rendered(view, page)


def test_missing_artifact_and_automatic_cpu_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "EVAL", tmp_path)
    monkeypatch.setattr(data.torch.cuda, "is_available", lambda: False)
    view = app()
    assert_rendered(view, "SentinelVision")
    assert any("missing" in item.value for item in view.info)
    assert any("CPU active" in item.value for item in view.caption)
    widget(view.sidebar.radio, "Navigation").set_value("Robustness").run()
    assert not view.exception
    assert any("Saved benchmark" in item.value for item in view.info)


def test_image_validation_and_quality(image_bytes):
    image, image_format = data.decode(image_bytes, "surface.png")
    assert image_format == "PNG"
    assert data.diagnostics(image) == {"width": 48, "height": 32, "brightness": 140, "contrast": 0, "laplacian": 0}
    for content, name in [(b"corrupt", "surface.png"), (image_bytes, "wrong.jpg"), (image_bytes, "image.gif")]:
        with pytest.raises(ValueError):
            data.decode(content, name)


def test_export_escapes_spreadsheet_formulas():
    output = data.csv_bytes(pd.DataFrame({"file": ["=1+1.png", "regular.jpg"], "confidence": [0.5, 0.9]}))
    assert b"'=1+1.png" in output
    assert b"regular.jpg,0.9" in output


@pytest.fixture
def checkpoint():
    checkpoint = data.ROOT / "models/task03/resnet18/best.pt"
    if not checkpoint.exists():
        pytest.skip("Run Task 03 to enable dashboard tests against the trained checkpoint.")
    return checkpoint


def test_model_cache_and_single_upload(checkpoint, image_bytes):
    assert data.model("resnet18", "cpu")[0] is data.model("resnet18", "cpu")[0]
    view = app("Surface Inspection")
    widget(view.selectbox, "Inference device").set_value("CPU")
    view.file_uploader[0].set_value(("surface.png", image_bytes, "image/png")).run()
    widget(view.button, "Classify surface").click().run()
    assert_rendered(view, "Surface Inspection")
    assert {"Predicted class", "Live inference", "Laplacian variance"} <= {metric.label for metric in view.metric}
    view.checkbox(key="surface_show_cam").check().run()
    view.selectbox(key="surface_target").set_value("Scratches")
    view.slider(key="surface_opacity").set_value(0.7).run()
    assert_rendered(view, "Surface Inspection")
    assert len(view.get("image")) >= 4
    view.file_uploader[0].set_value(("broken.png", b"broken", "image/png")).run()
    assert any("corrupted" in item.value for item in view.error)
    assert not view.exception


def test_batch_upload_invalid_row_filter_and_export(checkpoint, image_bytes):
    view = app("Batch Inspection")
    widget(view.selectbox, "Inference device").set_value("CPU")
    view.file_uploader[0].set_value([("surface.png", image_bytes, "image/png"), ("broken.png", b"broken", "image/png")]).run()
    widget(view.button, "Run batch").click().run()
    assert_rendered(view, "Batch Inspection")
    assert {item.label: item.value for item in view.metric} == {"Classified": "1", "Skipped": "1"}
    filtered = widget(view.selectbox, "Filter results").set_value("Skipped").run()
    assert filtered.dataframe[0].value["file"].tolist() == ["broken.png"]
    assert filtered.get("download_button")


def test_perturbation_controls(checkpoint, image_bytes):
    view = app("Robustness")
    widget(view.selectbox, "Inference device").set_value("CPU")
    view.file_uploader[0].set_value(("surface.png", image_bytes, "image/png")).run()
    widget(view.selectbox, "Perturbation").set_value("contrast").run()
    view.slider(key="severity_contrast").set_value(0.3).run()
    widget(view.button, "Compare predictions").click().run()
    assert_rendered(view, "Robustness")
    assert any("Original class score" in item.value for item in view.caption)
