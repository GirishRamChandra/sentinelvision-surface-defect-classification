"""Dataset provenance, statistics and local class examples."""
import plotly.express as px
import streamlit as st

from . import data as d
from .analytics import chart


def dataset(_device: str):
    st.title("Dataset Explorer")
    st.markdown("[Assigned Kaggle release](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) "
                "· Kaustubh Dixit · [Original NEU benchmark](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/) "
                "· Kechen Song and Yunhui Yan")
    st.caption("Kaggle lists the redistribution license as Unknown. Images and derived examples are read from local files.")
    if not d.NEU.is_dir():
        st.info("Local dataset unavailable. Run the dataset acquisition and audit commands in the README.")
    summary = d.artifact(d.EDA / "summary.json")
    counts = d.artifact(d.TRAIN / "splits/counts.csv")
    cols = st.columns(5)
    columns = ["train", "validation", "test"]
    for column, label, value in zip(cols, ["Source images", "Active images", "Train", "Internal validation", "Held-out test"],
                                    [summary["images"], counts[columns].to_numpy().sum(), *[counts[k].sum() for k in columns]]):
        column.metric(label, f"{value:,}", border=True)
    table = counts.assign(Class=counts.label.map(d.DISPLAY)).rename(columns={
        "train": "Train", "validation": "Internal validation", "test": "Held-out test"
    })
    st.subheader("Class distribution")
    chart(px.bar(table, x="Class", y=["Train", "Internal validation", "Held-out test"], barmode="stack",
                 labels={"value": "Images"}, color_discrete_sequence=d.COLORS))
    images = d.artifact(d.EDA / "images.csv")
    images["Class"] = images.label.map(d.DISPLAY)
    st.subheader("Image properties")
    st.dataframe(images.groupby(["width", "height", "format", "channels"], as_index=False).size(), hide_index=True)
    a, b = st.columns(2)
    for column, key, label in ((a, "brightness", "Brightness"), (b, "contrast", "Contrast")):
        with column:
            st.markdown(f"**{label} distribution**")
            chart(px.box(images, x=key, y="Class", color_discrete_sequence=d.COLORS,
                         labels={key: f"{label} (8-bit intensity levels)"}))
    st.subheader("Class examples")
    selected = st.selectbox("Defect class", list(d.DISPLAY), format_func=d.DISPLAY.get)
    examples = images.loc[images.label.eq(selected), "path"].sort_values()
    usable = [path for path in examples if d.dataset_path(path).is_file()][:4]
    if usable:
        for column, path in zip(st.columns(4), usable):
            source = d.dataset_path(path)
            column.image(d.open_image(source), caption=source.stem, width="stretch")
    else:
        st.info("Acquire the local dataset to view images.")
    with st.expander("Saved exploratory figures"):
        files = sorted((d.EDA / "figures").glob("*.png"))
        if files:
            names = {file.stem.replace("_", " ").title(): file for file in files}
            figure = st.selectbox("EDA figure", list(names))
            st.image(str(names[figure]), width="stretch")
        else:
            st.info("Run the Task 02 EDA command to generate local figures.")
    st.subheader("Duplicates and annotations")
    st.write("One byte-identical pair stays in a single training group. One potential near-duplicate crossing source "
             "partitions was excluded from training. The remaining active partitions have disjoint known groups.")
    st.write("Classification labels come from image folders. Detection XML can contain additional object classes. "
             "The annotation for crazing_240 is stored in a different source partition from its image.")
