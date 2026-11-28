"""Surface and batch inspection, explanations, and the perturbation playground."""
import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from . import data as d
from ..gradcam import explain_image
from ..robustness import SEVERITIES, perturb

INPUT_NOTE = ("The model ranks six defect classes. The dataset has no verified defect-free class, "
              "so the model cannot determine whether a surface is healthy or defective.")
PERTURBATIONS = {
    "noise": ("Gaussian noise", "Noise standard deviation", 0, 50, 15, 1),
    "blur": ("Gaussian blur", "Blur radius (px)", 0.0, 6.0, 1.5, 0.25),
    "brightness": ("Brightness", "Brightness multiplier", 0.1, 2.0, 0.5, 0.05),
    "contrast": ("Contrast", "Contrast multiplier", 0.1, 2.0, 0.5, 0.05),
    "jpeg": ("JPEG compression", "JPEG quality", 5, 100, 35, 1),
}


def example_rows() -> pd.DataFrame:
    rows = d.artifact(d.EVAL / "explanations/examples.csv")
    return rows[rows.source.map(lambda item: d.dataset_path(item).is_file())]


def example_label(row) -> str:
    return f"{d.DISPLAY[row.actual]} · {row.stem}" + (" · misclassified" if row.actual != row.predicted else "")


def image_input(key: str):
    mode = st.radio("Image source", ["Upload image", "Local example"], horizontal=True, key=f"{key}_source")
    if mode == "Upload image":
        upload = st.file_uploader("PNG or JPEG · up to 12 MiB", type=["png", "jpg", "jpeg"], key=f"{key}_upload")
        if upload is None:
            return None
        filename, contents = upload.name, upload.getvalue()
    else:
        try:
            choices = example_rows()
        except (FileNotFoundError, ValueError, OSError):
            choices = pd.DataFrame()
        records = {example_label(row): d.dataset_path(row.source) for row in choices.itertuples()}
        if not records:
            for label, display in d.DISPLAY.items():
                paths = sorted(d.NEU.glob(f"*/images/{label}/*.jpg"))
                if paths:
                    records[f"{display} · {paths[0].stem}"] = paths[0]
        if not records:
            st.info("Local examples are unavailable. Follow the README dataset setup or upload an image.")
            return None
        choice = st.selectbox("Example", list(records), key=f"{key}_example")
        path = records[choice]
        filename, contents = path.name, path.read_bytes()
    image, format_name = d.decode(contents, filename)
    return image, filename, format_name, len(contents), hashlib.sha256(contents).hexdigest()


def model_choice(key: str):
    return st.selectbox("Inference model", list(d.MODELS), index=1, format_func=d.MODELS.get, key=f"{key}_model")


def explanation_controls(key: str):
    labels = ["Predicted class", *d.DISPLAY.values()]
    selected = st.selectbox("Explanation target", labels, key=f"{key}_target")
    target = labels.index(selected) - 1
    opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.45, 0.05, key=f"{key}_opacity")
    return None if target < 0 else target, opacity


def render_explanation(image, predictor, lock, target, opacity):
    with lock:
        result = explain_image(predictor, image, target=target, alpha=opacity)
    original, heatmap, overlay = st.columns(3)
    original.image(image, caption="Original", width="stretch")
    heatmap.image(np.rint(result.heatmap * 255).astype(np.uint8), caption=f"Activation · {d.DISPLAY[result.target]}",
                  width="stretch")
    overlay.image(result.overlay, caption="Grad-CAM overlay", width="stretch")
    return result


def quality_panel(image, format_name, size):
    values = d.diagnostics(image)
    with st.expander("Image quality diagnostics", expanded=True):
        dims, light, contrast, sharp = st.columns(4)
        dims.metric("Dimensions", f"{image.width} × {image.height}")
        light.metric("Mean brightness", f"{values['brightness']:.1f}")
        contrast.metric("Intensity SD", f"{values['contrast']:.1f}")
        sharp.metric("Laplacian variance", f"{values['laplacian']:.1f}")
        st.caption(f"{format_name} · {size / 1024:.1f} KiB. Grayscale intensity scale 0–255.")
        try:
            limits = d.reference()
        except (OSError, ValueError):
            st.info("Training reference unavailable. Acquire the local dataset and regenerate the Task 03 manifests.")
            return
        names = {"width": "width", "height": "height", "brightness": "brightness",
                 "contrast": "contrast", "laplacian": "Laplacian variance"}
        flags = [label for field, label in names.items()
                 if not limits.loc[field, "lower"] <= values[field] <= limits.loc[field, "upper"]]
        if flags:
            st.warning("Outside the training reference range: " + ", ".join(flags) + ".")
        st.caption("The reference uses the 1st and 99th percentiles of Task 03 training images only. "
                   "These descriptive checks do not gate classification or validate out-of-distribution detection.")
        st.dataframe(limits.rename(index=names).round(2), width="stretch")


def surface(device: str):
    st.title("Surface Inspection")
    st.caption(INPUT_NOTE)
    model_name = model_choice("surface")
    details = image_input("surface")
    if details is None:
        return
    image, filename, format_name, size, digest = details
    preview, result_column = st.columns([1, 1.2], vertical_alignment="top")
    preview.image(image, caption=filename, width="stretch")
    token = (digest, model_name, device)
    with result_column:
        if st.button("Classify surface", type="primary"):
            predictor, lock = d.model(model_name, device)
            prediction, duration = d.predict_timed(predictor, lock, image)
            st.session_state["surface_result"] = token, prediction, duration
        result = st.session_state.get("surface_result")
        if result and result[0] == token:
            prediction, duration = result[1:]
            st.metric("Predicted class", d.DISPLAY[prediction.label])
            score, timing = st.columns(2)
            score.metric("Top softmax score", f"{prediction.confidence:.2%}")
            timing.metric("Live inference", f"{duration:.1f} ms")
            st.caption("Live time includes preprocessing, device transfer and scoring. Grad-CAM runs separately.")
            top_k = st.slider("Top classes", 1, 6, 3)
            chart = pd.DataFrame({"Class": [d.DISPLAY[item.label] for item in prediction.top_scores[:top_k]],
                                  "Softmax score": [item.score for item in prediction.top_scores[:top_k]]})
            figure = px.bar(chart, x="Softmax score", y="Class", orientation="h", range_x=[0, 1])
            figure.update_xaxes(tickformat=".0%")
            figure.update_yaxes(autorange="reversed")
            figure.update_traces(marker_color=d.COLORS[0])
            st.plotly_chart(figure, width="stretch")
            st.write(d.DEFECTS[prediction.label])
    quality_panel(image, format_name, size)
    if result and result[0] == token and model_name == "resnet18":
        with st.expander("Grad-CAM explanation"):
            if st.checkbox("Show Grad-CAM", key="surface_show_cam"):
                target, opacity = explanation_controls("surface")
                render_explanation(image, *d.model(model_name, device), target, opacity)
    with st.expander("Defect reference"):
        for label, description in d.DEFECTS.items():
            st.markdown(f"**{d.DISPLAY[label]}** · {description}")


def batch(device: str):
    st.title("Batch Inspection")
    st.caption(INPUT_NOTE)
    model_name = model_choice("batch")
    with st.expander("Upload limits"):
        count = st.number_input("Maximum files", 1, d.MAX_FILES, d.MAX_FILES)
        per_file = st.number_input("Maximum size per file (MiB)", 1, d.MAX_FILE_MIB, d.MAX_FILE_MIB)
        total = st.number_input("Maximum total size (MiB)", 1, d.MAX_TOTAL_MIB, d.MAX_TOTAL_MIB)
        st.caption("PNG and JPEG only. Each image is limited to 12 megapixels. Inference processes up to eight images at a time.")
    uploads = st.file_uploader("Upload images", accept_multiple_files=True, type=["png", "jpg", "jpeg"])
    st.caption("Images stay in the live upload session. The application does not write them to disk.")
    if not uploads:
        st.session_state.pop("batch_result", None)
        return
    token = (tuple((upload.file_id, upload.name, upload.size) for upload in uploads),
             model_name, device, count, per_file, total)
    if st.button("Run batch", type="primary"):
        st.session_state.pop("batch_result", None)
        bar = st.progress(0, text="Validating images")
        results = d.batch_results(uploads, *d.model(model_name, device), max_files=count, max_mib=per_file,
                                  max_total_mib=total,
                                  progress=lambda done, length: bar.progress(done / length, text=f"Processed {done} of {length}"))
        st.session_state["batch_result"] = token, results
    saved = st.session_state.get("batch_result")
    if not saved or saved[0] != token:
        return
    results = saved[1]
    valid = results[results["class"].notna()]
    left, right = st.columns(2)
    left.metric("Classified", len(valid))
    right.metric("Skipped", len(results) - len(valid))
    if not valid.empty:
        classes = valid["class"].value_counts().rename_axis("Class").reset_index(name="Images")
        st.plotly_chart(px.bar(classes, x="Class", y="Images", color_discrete_sequence=d.COLORS), width="stretch")
    options = ["All", *sorted(valid["class"].unique()), "Skipped"]
    selected = st.selectbox("Filter results", options)
    filtered = (results if selected == "All" else
                results[results["class"].isna()] if selected == "Skipped" else results[results["class"].eq(selected)])
    st.dataframe(filtered, hide_index=True, width="stretch",
                 column_config={"confidence": st.column_config.NumberColumn("Softmax confidence", format="percent")})
    st.download_button("Download filtered CSV", d.csv_bytes(filtered), "sentinelvision_batch.csv", "text/csv")
    if not valid.empty:
        chosen = st.selectbox("Preview an image", [0, *valid.id],
                              format_func=lambda index: "No preview" if index == 0 else f"{index} · {uploads[index - 1].name}")
        if chosen:
            upload = uploads[chosen - 1]
            image, _ = d.decode(upload.getvalue(), upload.name, per_file)
            st.image(image, width=350, caption=upload.name)


def explainability(device: str):
    st.title("Explainability")
    st.caption("ResNet-18 · Grad-CAM weights final convolutional activations by the gradients of a class score.")
    try:
        choices = example_rows()
    except (OSError, ValueError):
        choices = pd.DataFrame()
    if choices.empty:
        st.info("Acquire the dataset and regenerate Task 04 results to enable labeled examples.")
        return
    records = {example_label(row): row for row in choices.itertuples()}
    chosen = st.selectbox("Labeled example", list(records))
    row = records[chosen]
    a, b, c = st.columns(3)
    a.metric("Actual", d.DISPLAY[row.actual])
    b.metric("Saved prediction", d.DISPLAY[row.predicted])
    c.metric("Saved softmax score", f"{row.confidence:.2%}")
    target, opacity = explanation_controls("explorer")
    render_explanation(d.open_image(d.dataset_path(row.source)), *d.model("resnet18", device), target, opacity)
    st.info("Grad-CAM is coarse model attribution. Its localization accuracy and causal interpretation remain unverified.")


def playground(device: str):
    st.subheader("Perturbation playground")
    st.caption("Live experiments on one input. The saved benchmark above stays fixed.")
    details = image_input("robustness")
    if details is None:
        return
    image, _, _, _, digest = details
    kind = st.selectbox("Perturbation", list(SEVERITIES), format_func=lambda item: PERTURBATIONS[item][0])
    _, label, minimum, maximum, default, step = PERTURBATIONS[kind]
    severity = st.slider(label, minimum, maximum, default, step, key=f"severity_{kind}")
    altered = perturb(image, kind, severity, seed=42)
    left, right = st.columns(2)
    left.image(image, caption="Original", width="stretch")
    right.image(altered, caption="Transformed", width="stretch")
    token = (digest, device, kind, severity)
    if st.button("Compare predictions", type="primary"):
        predictor, lock = d.model("resnet18", device)
        with lock:
            before, after = predictor.predict_batch([image, altered], top_k=6)
        st.session_state["playground_result"] = token, before, after
    result = st.session_state.get("playground_result")
    if result and result[0] == token:
        _, before, after = result
        left.metric(d.DISPLAY[before.label], f"{before.confidence:.2%}")
        right.metric(d.DISPLAY[after.label], f"{after.confidence:.2%}", f"{(after.confidence - before.confidence) * 100:+.2f} pp",
                     delta_color="off")
        reference = next(item.score for item in after.top_scores if item.label == before.label)
        st.caption(f"Original class score after perturbation · {reference:.2%} ({(reference - before.confidence) * 100:+.2f} pp).")
