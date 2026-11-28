"""Checkpoint-backed inference shared by evaluation and future interfaces."""
from collections.abc import Iterable
from dataclasses import dataclass
import io
from itertools import islice
import math
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from .dataset import build_transform
from .networks import ARCHITECTURES, build_model, parameter_counts
from .train import load_checkpoint
from .validate import CLASSES

if TYPE_CHECKING:
    from .gradcam import Explanation

ImageInput = Image.Image | bytes | str | Path


@dataclass(frozen=True)
class ClassScore:
    label: str
    score: float


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    top_scores: tuple[ClassScore, ...]
    abstained: bool
    explanation: "Explanation | None" = None


@dataclass(frozen=True)
class ValidationAbstention:
    """Threshold fitted from internal validation confidence for target coverage."""
    threshold: float

    def __post_init__(self):
        if not 0 <= self.threshold <= 1:
            raise ValueError("Threshold must lie in [0, 1].")

    @classmethod
    def fit(cls, validation_confidence: Iterable[float], target_coverage: float) -> "ValidationAbstention":
        scores = sorted(validation_confidence, reverse=True)
        if not scores or not 0 < target_coverage <= 1 or any(not 0 <= score <= 1 for score in scores):
            raise ValueError("Provide valid internal validation scores and target coverage in (0, 1].")
        return cls(float(scores[math.ceil(len(scores) * target_coverage) - 1]))


def open_image(source: ImageInput) -> Image.Image:
    """Decode fully, apply EXIF orientation, and normalize supported raster modes."""
    try:
        if isinstance(source, Image.Image):
            return _validated_image(source)
        if not isinstance(source, (bytes, str, Path)):
            raise ValueError("Provide an image, path, or bytes.")
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as image:
            return _validated_image(image)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError(f"Cannot decode image: {error}") from error


def _validated_image(image: Image.Image) -> Image.Image:
    if min(image.size) < 1 or image.width * image.height > 40_000_000:
        raise ValueError("Image must have between 1 and 40 million pixels.")
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError("Provide a single-frame image.")
    return ImageOps.exif_transpose(image).convert("L" if image.mode == "L" else "RGB")


class Predictor:
    def __init__(self, checkpoint: Path, architecture: str = "resnet18", device: str = "cpu"):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda") or (self.device.type == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"Device unavailable: {device}")
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {architecture}")
        self.model = build_model(architecture, pretrained=False)
        saved = load_checkpoint(checkpoint, self.model)
        self.metadata = saved["metadata"]
        if self.metadata["architecture"] != architecture or tuple(self.metadata["classes"]) != CLASSES:
            raise ValueError("Checkpoint architecture or class order differs from the inference configuration.")
        if not all(bool(torch.isfinite(value).all()) for value in self.model.state_dict().values()):
            raise ValueError("Checkpoint contains nonfinite state.")
        self.model.to(self.device, memory_format=torch.channels_last).eval()
        self.architecture = architecture
        self.channels = 1 if architecture == "cnn" else 3
        self.image_size = int(self.metadata["config"]["image_size"])
        self.transform = build_transform(self.image_size, self.channels, training=False)
        self.parameters = parameter_counts(self.model)["parameters"]

    @torch.inference_mode()
    def logits(self, batch: torch.Tensor) -> torch.Tensor:
        return self.model(batch.to(self.device, memory_format=torch.channels_last))

    def predict(self, source: ImageInput, *, top_k: int = 3, explain: bool = False,
                target: int | None = None, abstention: ValidationAbstention | None = None) -> Prediction:
        image = open_image(source)
        prediction = self.predict_batch([image], top_k=top_k, abstention=abstention)[0]
        if not explain:
            return prediction
        from .gradcam import explain_image
        return Prediction(prediction.label, prediction.confidence, prediction.top_scores,
                          prediction.abstained, explain_image(self, image, target=target))

    def predict_batch(self, sources: Iterable[ImageInput], *, top_k: int = 3, batch_size: int = 32,
                      abstention: ValidationAbstention | None = None) -> list[Prediction]:
        if not 1 <= top_k <= len(CLASSES) or batch_size < 1:
            raise ValueError("Invalid top-k or batch size.")
        pending = iter(sources)
        results = []
        while chunk := list(islice(pending, batch_size)):
            inputs = torch.stack([self.transform(open_image(source)) for source in chunk])
            logits = self.logits(inputs)
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Inference returned nonfinite logits.")
            ranked_indices = logits.argsort(dim=1, descending=True, stable=True)[:, :top_k].cpu()
            scores = logits.double().softmax(dim=1).cpu()
            for values, indices in zip(scores, ranked_indices, strict=True):
                ranked = tuple(ClassScore(CLASSES[index], float(values[index])) for index in indices)
                best = ranked[0]
                results.append(Prediction(best.label, best.score, ranked,
                                          abstention is not None and best.score < abstention.threshold))
        return results
