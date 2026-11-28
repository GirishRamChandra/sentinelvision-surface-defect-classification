"""Overview and frozen benchmark views."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import data as d
from .inspection import PERTURBATIONS, playground


def metrics_table() -> pd.DataFrame:
    frame = d.artifact(d.EVAL / "comparison.csv")
    return frame.assign(Model=frame.architecture.map(d.MODELS))


def chart(figure, *, percent_axis=None):
    figure.update_layout(margin=dict(l=10, r=10, t=24, b=12), legend_title_text="")
    if percent_axis == "y":
        figure.update_yaxes(tickformat=".0%")
    elif percent_axis == "x":
        figure.update_xaxes(tickformat=".0%")
    st.plotly_chart(figure, width="stretch")


def overview(device: str):
    st.title("SentinelVision")
    st.caption("Intelligent Industrial Surface Defect Classification and Explainable Visual Inspection")
    selection = d.artifact(d.TRAIN / "selection.json")
    active = selection["architecture"]
    st.markdown(f"**Selected model** · {d.MODELS[active]}  **Inference device** · {device.upper()}")
    if not (d.ROOT / "models/task03" / active / "best.pt").is_file():
        st.warning("The selected checkpoint is missing. See the README for regeneration commands.")
    frame = metrics_table()
    row = frame.loc[frame.architecture.eq(active)].iloc[0]
    st.subheader("Held-out benchmark")
    for column, (label, value) in zip(st.columns(3), (
        ("Accuracy", f"{row.accuracy:.2%}"), ("Macro F1", f"{row.macro_f1:.2%}"),
        ("Correct predictions", f"{int(row.correct)} / {int(row.correct + row.incorrect)}"),
    )):
        column.metric(label, value, border=True)
    for column, (label, value) in zip(st.columns(3), (
        ("Defect classes", str(len(d.DISPLAY))), ("Median GPU forward pass", f"{row.latency_median_ms:.2f} ms"),
        ("Macro OvR ROC AUC", f"{row.roc_auc_macro_ovr:.6f}"),
    )):
        column.metric(label, value, border=True)
    st.caption("Saved Task 04 benchmark. Latency excludes image decoding, preprocessing and device transfer.")
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Model comparison")
        scores = frame.rename(columns={"accuracy": "Accuracy", "macro_f1": "Macro F1"})
        chart(px.bar(scores, x="Model", y=["Accuracy", "Macro F1"], barmode="group", range_y=[0, 1.05], height=320,
                     labels={"value": "Held-out score", "variable": "Metric"},
                     color_discrete_sequence=d.COLORS), percent_axis="y")
    with right:
        st.subheader("Dataset partitions")
        counts = d.artifact(d.TRAIN / "splits/counts.csv")
        partitions = pd.DataFrame({"Partition": ["Train", "Internal validation", "Held-out test"],
                                   "Images": [counts[name].sum() for name in ("train", "validation", "test")]})
        figure = px.bar(partitions, x="Images", y="Partition", orientation="h", color_discrete_sequence=d.COLORS,
                        text="Images", height=320, range_x=[0, partitions.Images.max() * 1.17])
        figure.update_yaxes(autorange="reversed", title=None)
        chart(figure)
    st.subheader("Inspection workflow")
    st.markdown("**Image validation** → **224 × 224 preprocessing** → **Frozen classifier** → "
                "**Ranked defect scores** → **Optional ResNet-18 Grad-CAM**")
    st.write("Training used a group-aware split of the supplied training partition. Internal validation macro F1 "
             "selected checkpoints. The supplied validation partition was reserved for the held-out benchmark.")
    st.info("Educational research prototype. The model covers six defect classes and lacks a verified clean class. "
            "Benchmark results and synthetic stress tests do not establish performance on production surfaces.")


def model_analytics(_device: str):
    st.title("Model Analytics")
    frame = metrics_table()
    st.caption(f"Frozen held-out test partition · {int(frame.correct.iloc[0] + frame.incorrect.iloc[0])} images. "
               "Internal validation was used for selection and remains separate.")
    metrics = {"accuracy": "Accuracy", "macro_precision": "Macro precision", "macro_recall": "Macro recall",
               "macro_f1": "Macro F1", "weighted_f1": "Weighted F1", "roc_auc_macro_ovr": "Macro OvR AUC"}
    table = frame.assign(**{"Checkpoint MiB": frame.checkpoint_bytes / d.MIB})[
        ["Model", *metrics.keys(), "parameters", "Checkpoint MiB", "latency_median_ms", "latency_p95_ms"]]
    table = table.rename(columns={**metrics, "parameters": "Parameters", "latency_median_ms": "Median GPU ms",
                                  "latency_p95_ms": "p95 GPU ms"})
    st.dataframe(table, hide_index=True, column_config={
        **{label: st.column_config.NumberColumn(format="percent") for label in metrics.values() if label != "Macro OvR AUC"},
        "Macro OvR AUC": st.column_config.NumberColumn(format="%.6f"),
    })
    cnn = frame.set_index("architecture").loc["cnn"]
    resnet = frame.set_index("architecture").loc["resnet18"]
    st.write(f"ResNet-18 scored {(resnet.macro_f1-cnn.macro_f1)*100:.2f} percentage points higher in macro F1. "
             f"The Custom CNN checkpoint is {resnet.checkpoint_bytes/cnn.checkpoint_bytes:.0f}× smaller and its "
             f"median GPU forward pass is {resnet.latency_median_ms/cnn.latency_median_ms:.1f}× faster on the saved benchmark.")
    latency = frame.rename(columns={"latency_median_ms": "Median", "latency_p95_ms": "95th percentile"})
    chart(px.bar(latency, x="Model", y=["Median", "95th percentile"],
                 labels={"value": "GPU forward pass (ms)"}, barmode="group", color_discrete_sequence=d.COLORS))
    st.subheader("Bootstrap intervals")
    intervals = []
    for name in frame.architecture:
        bootstrap = d.artifact(d.EVAL / name / "metrics.json")["bootstrap"]
        intervals.append({"Model": d.MODELS[name],
                          **{label: "–".join(f"{value:.2%}" for value in bootstrap[key])
                             for label, key in (("Accuracy 95% CI", "accuracy_95_ci"), ("Macro F1 95% CI", "macro_f1_95_ci"))}})
    st.dataframe(pd.DataFrame(intervals), hide_index=True)
    st.caption("2,000 class-stratified bootstrap draws on this held-out sample. Intervals omit acquisition and training variability.")
    name = st.selectbox("Model detail", list(d.MODELS), index=1, format_func=d.MODELS.get)
    confusion = d.artifact(d.EVAL / name / "confusion.csv").set_index("actual")
    labels = [d.DISPLAY[label] for label in confusion.index]
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        figure = px.imshow(confusion.to_numpy(), x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                           labels={"x": "Predicted", "y": "Actual", "color": "Images"})
        chart(figure)
    with right:
        st.subheader("One-vs-rest ROC")
        roc = d.artifact(d.EVAL / name / "roc.csv").assign(Class=lambda rows: rows.label.map(d.DISPLAY))
        figure = px.line(roc, x="fpr", y="tpr", color="Class", color_discrete_sequence=d.COLORS,
                         labels={"fpr": "False positive rate", "tpr": "True positive rate"})
        figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color="gray"))
        chart(figure)
    st.subheader("Per-class metrics")
    per_class = d.artifact(d.EVAL / name / "per_class.csv")
    per_class["label"] = per_class.label.map(d.DISPLAY)
    st.dataframe(per_class, hide_index=True, column_config={
        label: st.column_config.NumberColumn(format="percent") for label in ("precision", "recall", "f1")
    })
    st.subheader("ResNet-18 confidence")
    calibration = d.artifact(d.EVAL / "calibration.json")["held_out_raw"]
    a, b = st.columns(2)
    a.metric("Expected calibration error", f"{calibration['ece']:.5f}")
    b.metric("Multiclass Brier score", f"{calibration['brier']:.5f}")
    reliability = d.artifact(d.EVAL / "reliability.csv").dropna(subset=["accuracy"])
    preds = d.artifact(d.EVAL / "resnet18/predictions.csv")
    preds["Outcome"] = preds.correct.map({True: "Correct", False: "Incorrect"})
    left, right = st.columns(2)
    with left:
        st.markdown("**Reliability diagram**")
        figure = px.scatter(reliability, x="confidence", y="accuracy", size="count", range_x=[0, 1.05],
                            range_y=[0, 1.05], labels={"confidence": "Mean confidence", "accuracy": "Observed accuracy"})
        figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color="gray"))
        chart(figure, percent_axis="y")
    with right:
        st.markdown("**Confidence distribution**")
        chart(px.histogram(preds, x="confidence", color="Outcome", barmode="overlay", log_y=True,
                           labels={"confidence": "Top softmax score"}, color_discrete_sequence=d.COLORS), percent_axis="x")
    st.markdown("**Confidence versus coverage**")
    coverage = d.artifact(d.EVAL / "coverage.csv")
    figure = px.line(coverage, x="coverage", y=["accuracy", "threshold"], labels={"value": "Score", "coverage": "Coverage"},
                     color_discrete_sequence=d.COLORS)
    figure.update_xaxes(tickformat=".0%")
    chart(figure, percent_axis="y")
    st.caption("Raw softmax scores. Temperature scaling was skipped because internal validation had zero classification errors.")


def robustness(device: str):
    st.title("Robustness")
    st.caption("Frozen ResNet-18 · held-out synthetic perturbation benchmark")
    try:
        clean = d.artifact(d.EVAL / "resnet18/metrics.json")
        sweep = d.artifact(d.EVAL / "robustness.csv")
    except (OSError, ValueError):
        st.info("Saved benchmark is unavailable. Regenerate Task 04 artifacts using the README.")
    else:
        a, b = st.columns(2)
        a.metric("Clean accuracy", f"{clean['accuracy']:.2%}", border=True)
        b.metric("Clean macro F1", f"{clean['macro_f1']:.2%}", border=True)
        kind = st.selectbox("Benchmark perturbation", list(PERTURBATIONS),
                            format_func=lambda value: PERTURBATIONS[value][0])
        subset = sweep.loc[sweep.perturbation.eq(kind)].copy()
        subset["Setting"] = subset.severity.map(lambda value: f"{value:g}")
        fig = go.Figure()
        for key, label, color in zip(("accuracy_drop", "macro_f1_drop"), ("Accuracy drop", "Macro F1 drop"), d.COLORS):
            fig.add_scatter(x=["Clean", *subset.Setting], y=[0, *subset[key].mul(100)], mode="lines+markers",
                            name=label, line_color=color)
        fig.update_layout(xaxis_title=PERTURBATIONS[kind][1], yaxis_title="Drop (percentage points)")
        chart(fig)
        st.dataframe(subset[["Setting", "accuracy", "macro_f1", "accuracy_drop", "macro_f1_drop"]], hide_index=True,
                     column_config={key: st.column_config.NumberColumn(format="percent")
                                    for key in ("accuracy", "macro_f1", "accuracy_drop", "macro_f1_drop")})
    st.info("Controlled perturbations measure sensitivity on this dataset. Industrial reliability remains unverified.")
    playground(device)
