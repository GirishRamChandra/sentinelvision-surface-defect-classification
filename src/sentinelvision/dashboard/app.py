"""Streamlit routing and common layout."""
import pickle

import pandas as pd
import streamlit as st

from . import analytics, data, explorer, inspection

PAGES = {
    "Overview": analytics.overview,
    "Surface Inspection": inspection.surface,
    "Batch Inspection": inspection.batch,
    "Model Analytics": analytics.model_analytics,
    "Explainability": inspection.explainability,
    "Robustness": analytics.robustness,
    "Dataset Explorer": explorer.dataset,
}


def main():
    st.set_page_config(page_title="SentinelVision", layout="wide", initial_sidebar_state="expanded")
    st.html("""<style>
        .block-container { max-width: 1480px; padding-top: 2.55rem; }
        [data-testid="stMetric"] { min-width: 0; }
        [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
        @media (max-width: 650px) {
            .block-container { padding-top: 2rem; padding-inline: 1rem; }
            [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: min(100%, 10rem); }
        }
        </style>""")
    with st.sidebar:
        st.title("SentinelVision")
        st.caption("Industrial surface inspection")
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
        st.divider()
        choice = st.selectbox("Inference device", ["Auto", "CPU"])
        device = data.resolve_device(choice)
        st.caption("CUDA active" if device == "cuda" else "CPU active · CUDA not used")
        st.caption("Educational research prototype")
    try:
        PAGES[page](device)
    except FileNotFoundError:
        st.info("A required local artifact is missing. See the README to acquire the dataset, regenerate checkpoints, "
                "or rerun held-out evaluation.")
    except (OSError, ValueError, KeyError, IndexError, pd.errors.ParserError, RuntimeError, pickle.UnpicklingError) as error:
        st.error(f"Unable to complete this view. {error}")
