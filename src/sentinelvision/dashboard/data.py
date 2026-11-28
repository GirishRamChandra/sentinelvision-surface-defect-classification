"""Trusted local artifacts and bounded image processing for the dashboard."""
import hashlib
import io
import json
from pathlib import Path
import re
from threading import RLock
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch

from ..inference import Predictor, open_image
from ..validate import CLASSES

ROOT = Path(__file__).resolve().parents[3]
NEU = ROOT / "data/neu/original/NEU-DET"
EDA = ROOT / "results/neu"
EVAL = ROOT / "results/task04"
TRAIN = ROOT / "results/task03"
MODELS = {"cnn": "Custom CNN", "resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}
DISPLAY = dict(zip(CLASSES, ("Crazing", "Inclusion", "Patches", "Pitted surface", "Rolled-in scale", "Scratches"), strict=True))
MAX_FILE_MIB = 12
MAX_TOTAL_MIB = 60
MAX_PIXELS = 12_000_000
MAX_FILES = 48
CHUNK_SIZE = 8
MIB = 2**20
COLORS = ["#38C8F4", "#839AF7", "#4D81DD", "#B1A0F4", "#75C9E0", "#B9CBE5"]
DEFECTS = {
    "crazing": "Fine interconnected cracking. Inspect the pattern under even lighting and compare its extent across nearby areas.",
    "inclusion": "Localized marks that can be associated with foreign material. Compare the region with nearby texture and check it under another light angle.",
    "patches": "Irregular areas of distinct texture or tone. Check whether the pattern persists as illumination changes.",
    "pitted_surface": "Small depressions or cavity-like spots. Check their distribution under consistent lighting.",
    "rolled-in_scale": "Irregular surface marks associated with scale pressed into steel during rolling. Compare with the rolling direction and surrounding finish.",
    "scratches": "Linear marks on the surface. Inspect their orientation and continuity and check for reflections that could mimic them.",
}


@st.cache_data(show_spinner=False)
def _read(path: Path, signature: tuple[int, int]):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return pd.read_csv(path)


def artifact(path: Path):
    info = path.stat()
    return _read(path, (info.st_mtime_ns, info.st_size))


def resolve_device(choice: str) -> str:
    return "cuda" if choice != "CPU" and torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner=False, max_entries=6)
def _model(path: Path, architecture: str, device: str, signature: tuple[int, int]):
    return Predictor(path, architecture, device), RLock()


def model(architecture: str, device: str):
    if architecture not in MODELS:
        raise ValueError("Unknown checkpoint.")
    path = ROOT / "models/task03" / architecture / "best.pt"
    info = path.stat()
    return _model(path, architecture, device, (info.st_mtime_ns, info.st_size))


def dataset_path(relative: str) -> Path:
    path = (NEU / relative).resolve()
    if not path.is_relative_to(NEU.resolve()):
        raise ValueError("Example path is outside the local dataset.")
    return path


def decode(data: bytes, filename: str, max_mib: int = MAX_FILE_MIB):
    extension = Path(filename).suffix.lower()
    if extension not in (".png", ".jpg", ".jpeg") or len(data) > max_mib * MIB:
        raise ValueError(f"Use PNG or JPEG files up to {max_mib} MiB each.")
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as original:
            expected = "PNG" if extension == ".png" else "JPEG"
            if original.format != expected:
                raise ValueError("File extension and decoded image format differ.")
            if original.width * original.height > MAX_PIXELS:
                raise ValueError("Image exceeds the 12-megapixel decode limit.")
            return open_image(original), expected
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError("The image is corrupted or unsupported.") from error


def diagnostics(image: Image.Image) -> dict:
    pixels = np.asarray(image.convert("L"))
    return {"width": image.width, "height": image.height, "brightness": float(pixels.mean()),
            "contrast": float(pixels.std()), "laplacian": float(cv2.Laplacian(pixels, cv2.CV_64F).var())}


@st.cache_data(show_spinner=False)
def _reference(manifest: Path, digest: str) -> pd.DataFrame:
    rows = pd.read_csv(manifest)
    measurements = []
    for row in rows[rows.split.eq("train")].itertuples():
        measurements.append(diagnostics(open_image(dataset_path(row.path))))
    values = pd.DataFrame(measurements)
    if values.empty:
        raise ValueError("No training images available.")
    limits = values.quantile([0.01, 0.99]).T
    limits.columns = ["lower", "upper"]
    return limits


def reference() -> pd.DataFrame:
    manifest = TRAIN / "splits/manifest.csv"
    if not NEU.is_dir():
        raise FileNotFoundError("Local training images are unavailable.")
    return _reference(manifest, hashlib.sha256(manifest.read_bytes()).hexdigest())


def predict_timed(predictor, lock, image):
    with lock:
        if predictor.device.type == "cuda":
            torch.cuda.synchronize(predictor.device)
        started = time.perf_counter()
        answer = predictor.predict(image, top_k=len(CLASSES))
        if predictor.device.type == "cuda":
            torch.cuda.synchronize(predictor.device)
    return answer, (time.perf_counter() - started) * 1000


def csv_bytes(table: pd.DataFrame) -> bytes:
    safe = table.copy()
    for column in safe.select_dtypes(include=["object", "string"]):
        safe[column] = safe[column].map(lambda value: "'" + value if isinstance(value, str)
                                        and re.match(r"^[\s\x00-\x1f]*[=+@-]|^[\t\r\n]", value) else value)
    return safe.to_csv(index=False).encode("utf-8")


def batch_results(uploads, predictor, lock, *, max_files=MAX_FILES, max_mib=MAX_FILE_MIB,
                  max_total_mib=MAX_TOTAL_MIB, progress=lambda *_: None) -> pd.DataFrame:
    if len(uploads) > max_files or sum(item.size for item in uploads) > max_total_mib * MIB:
        raise ValueError(f"Select up to {max_files} files totaling {max_total_mib} MiB.")
    rows = []
    for start in range(0, len(uploads), CHUNK_SIZE):
        chunk = uploads[start:start + CHUNK_SIZE]
        valid = []
        for index, upload in enumerate(chunk, start=start):
            row = {"id": index + 1, "file": upload.name, "class": None, "confidence": None, "status": "Classified"}
            rows.append(row)
            try:
                image, _ = decode(upload.getvalue(), upload.name, max_mib)
                valid.append((row, image))
            except ValueError as error:
                row["status"] = str(error)
        if valid:
            with lock:
                answers = predictor.predict_batch((image for _, image in valid), top_k=1, batch_size=CHUNK_SIZE)
            for (row, _), result in zip(valid, answers, strict=True):
                row.update({"class": DISPLAY[result.label], "confidence": result.confidence})
        progress(min(start + len(chunk), len(uploads)), len(uploads))
    return pd.DataFrame(rows, columns=["id", "file", "class", "confidence", "status"])
