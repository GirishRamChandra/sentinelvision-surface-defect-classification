"""Deterministic pixel-space severity sweeps for the frozen selected model."""
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SEVERITIES = {
    "noise": (5, 15, 30),
    "blur": (0.75, 1.5, 3.0),
    "brightness": (0.75, 0.50, 0.25),
    "contrast": (0.75, 0.50, 0.25),
    "jpeg": (70, 35, 10),
}


def perturb(image: Image.Image, kind: str, severity: float, *, seed: int = 42) -> Image.Image:
    """Apply one condition before the training-compatible evaluation transform."""
    image = image.convert("RGB")
    if kind == "noise":
        rng = np.random.default_rng(seed)
        pixels = np.asarray(image, dtype=np.float32)
        # The same luminance noise is applied to every RGB channel.
        noise = rng.normal(0, severity, size=(*pixels.shape[:2], 1))
        return Image.fromarray(np.rint(np.clip(pixels + noise, 0, 255)).astype(np.uint8))
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(severity))
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(severity)
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance(severity)
    if kind == "jpeg":
        with io.BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=int(severity), subsampling=0)
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                return compressed.convert("RGB")
    raise ValueError(f"Unknown perturbation: {kind}")
