"""Predicted-class or target-class Grad-CAM for ResNet-18."""
from dataclasses import dataclass
from typing import TYPE_CHECKING

from matplotlib import colormaps
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .validate import CLASSES

if TYPE_CHECKING:
    from .inference import ImageInput, Predictor


@dataclass(frozen=True)
class Explanation:
    heatmap: np.ndarray
    overlay: Image.Image
    target: str
    predicted: str
    confidence: float


def class_activation_map(model, batch: torch.Tensor, target: int | None = None):
    if model.training or batch.ndim != 4 or tuple(batch.shape[:2]) != (1, 3):
        raise ValueError("Grad-CAM requires an evaluation-mode ResNet-18 and one RGB tensor.")
    if target is not None and (not isinstance(target, int) or not 0 <= target < len(CLASSES)):
        raise ValueError("Target must be a valid class index.")
    captured = []
    # Last spatial convolution, before the final residual addition and pooling.
    with torch.inference_mode(False), torch.enable_grad():
        inputs = batch.detach().clone().requires_grad_(True)
        hook = model.layer4[-1].conv2.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
        try:
            logits = model(inputs)
            predicted = int(logits.argmax(dim=1).item())
            index = predicted if target is None else target
            activation = captured[0]
            gradient = torch.autograd.grad(logits[0, index], activation)[0]
            raw = (gradient.mean(dim=(2, 3), keepdim=True) * activation).sum(dim=1, keepdim=True).relu()
            confidence = float(logits.detach().softmax(dim=1)[0, predicted])
        finally:
            hook.remove()
    if not bool(torch.isfinite(raw).all()) or not np.isfinite(confidence):
        raise ValueError("Grad-CAM encountered nonfinite model outputs.")
    return raw.detach(), index, predicted, confidence


def explain_image(predictor: "Predictor", source: "ImageInput", *, target: int | None = None,
                  alpha: float = 0.45, cmap: str = "magma") -> Explanation:
    from .inference import open_image

    if predictor.architecture != "resnet18":
        raise ValueError("Grad-CAM is configured for ResNet-18.")
    if not 0 <= alpha <= 1:
        raise ValueError("Overlay alpha must lie in [0, 1].")
    palette = colormaps[cmap]
    image = open_image(source)
    batch = predictor.transform(image).unsqueeze(0).to(predictor.device, memory_format=torch.channels_last)
    raw, index, predicted, confidence = class_activation_map(predictor.model, batch, target)
    heatmap = F.interpolate(raw, size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
    heatmap -= heatmap.min()
    maximum = heatmap.max()
    if maximum > torch.finfo(heatmap.dtype).eps:
        heatmap /= maximum
    else:
        heatmap.zero_()
    normalized = heatmap.cpu().numpy()
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    colors = palette(normalized)[..., :3] * 255
    opacity = alpha * normalized[..., None]
    overlay = Image.fromarray(np.rint(base * (1 - opacity) + colors * opacity).astype(np.uint8))
    return Explanation(normalized, overlay, CLASSES[index], CLASSES[predicted], confidence)
