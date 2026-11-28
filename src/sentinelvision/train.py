"""Train one SentinelVision model on CUDA without reading the test partition."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from .dataset import make_loader
from .networks import ARCHITECTURES, WEIGHTS, build_model, parameter_counts, set_training_phase
from .validate import CLASSES


@dataclass
class Config:
    epochs: int = 30
    batch_size: int = 32
    image_size: int = 224
    workers: int = 2
    seed: int = 42
    patience: int = 7
    warmup_epochs: int = 2
    cnn_lr: float = 0.001
    finetune_lr: float = 0.0001
    head_lr: float = 0.001
    weight_decay: float = 0.01


def metrics(confusion: torch.Tensor) -> dict[str, float]:
    matrix = confusion.to(dtype=torch.float64)
    true_positive = matrix.diag()
    actual, predicted = matrix.sum(dim=1), matrix.sum(dim=0)
    return {
        "accuracy": float(true_positive.sum() / matrix.sum().clamp_min(1)),
        "macro_precision": float((true_positive / predicted.clamp_min(1)).mean()),
        "macro_recall": float((true_positive / actual.clamp_min(1)).mean()),
        "macro_f1": float((2 * true_positive / (actual + predicted).clamp_min(1)).mean()),
    }


def save_checkpoint(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, model: nn.Module) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return checkpoint


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, scaler=None, optimizer=None, smoke=False):
    training = optimizer is not None
    loss_total = torch.zeros((), device="cuda")
    confusion = torch.zeros((6, 6), device="cuda", dtype=torch.int64)
    count = 0
    for images, labels in tqdm(loader, desc="Train" if training else "Validate", leave=False):
        images = images.to("cuda", non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to("cuda", non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.float16):
            logits = model(images)
            loss = criterion(logits, labels)
        if logits.shape != (len(labels), 6) or not bool(torch.isfinite(loss)):
            raise RuntimeError("Invalid classification logits or loss.")
        if training:
            scaler.scale(loss).backward()
            if smoke:
                scaler.unscale_(optimizer)
                gradients = [p.grad for p in model.parameters() if p.requires_grad]
                if logits.dtype != torch.float16 or any(
                    grad is None or not bool(torch.isfinite(grad).all()) for grad in gradients
                ) or not any(bool(grad.any()) for grad in gradients):
                    raise RuntimeError("Invalid AMP gradients or logits.")
            scaler.step(optimizer)
            scaler.update()
        loss_total += loss.detach() * len(labels)
        groups = 6 * labels + logits.detach().argmax(dim=1)
        confusion.view(-1).scatter_add_(0, groups, torch.ones_like(groups))
        count += len(labels)
        if smoke:
            break
    return {"loss": float(loss_total / count), **metrics(confusion.cpu())}


def train(name: str, config: Config, root: Path, manifest: Path, output: Path, checkpoints: Path,
          *, resume: bool = False, smoke: bool = False) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run on a host with access to the NVIDIA GPU.")
    if not 1 <= config.epochs <= 30 or config.patience < 1 or config.warmup_epochs < 1:
        raise ValueError("Expected 1–30 epochs and positive patience and warm-up.")
    if resume and smoke:
        raise ValueError("Smoke tests start from a fresh model.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    seed_everything(config.seed)
    channels = 1 if name == "cnn" else 3
    warmup_epochs = min(config.warmup_epochs, config.epochs - 1) if name in WEIGHTS else 0
    train_loader = make_loader(root, manifest, "train", image_size=config.image_size, channels=channels,
                               batch_size=config.batch_size, workers=config.workers, pin_memory=True)
    validation_loader = None if smoke else make_loader(
        root, manifest, "validation", image_size=config.image_size, channels=channels,
        batch_size=config.batch_size, workers=config.workers, pin_memory=True,
    )
    output.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    latest = checkpoints / "latest.pt"
    best_file = checkpoints / "best.pt"
    if not smoke and not resume and (latest.exists() or best_file.exists()):
        raise FileExistsError(f"{checkpoints} already contains training state. Use --resume or another path.")
    model = build_model(name, pretrained=not resume).to(device="cuda", memory_format=torch.channels_last)
    full_counts = parameter_counts(model)
    if name in WEIGHTS:
        set_training_phase(model, name, True)
    warmup_counts = parameter_counts(model)
    set_training_phase(model, name, False)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.cnn_lr, weight_decay=config.weight_decay, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    manifest_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    metadata = {
        "architecture": name, "pretrained_weights": str(WEIGHTS[name]) if name in WEIGHTS else None,
        "parameters": full_counts["parameters"], "trainable_finetune": full_counts["trainable"],
        "trainable_warmup": warmup_counts["trainable"] if name in WEIGHTS else None,
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "classes": list(CLASSES), "config": asdict(config), "manifest_sha256": manifest_digest,
    }
    history, best, stale = [], None, 0
    if resume:
        state = load_checkpoint(latest, model)
        for key in ("architecture", "config", "manifest_sha256", "pretrained_weights"):
            if state["metadata"][key] != metadata[key]:
                raise ValueError(f"Checkpoint {key} differs from the requested run.")
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best, stale = state["history"], state["best"], state["stale"]

    if smoke:
        torch.cuda.reset_peak_memory_stats()
        phases = (True, False) if name in WEIGHTS else (False,)
        report = []
        for warmup in phases:
            set_training_phase(model, name, warmup)
            result = run_epoch(model, train_loader, criterion, scaler, optimizer, smoke=True)
            report.append({"phase": "warmup" if warmup else "full", **result})
        payload = {**metadata, "steps": report, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        (output / "smoke.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload), flush=True)
        return

    def export_history():
        if history:
            pd.DataFrame(history).to_csv(output / "history.csv", index=False)

    export_history()
    for epoch in range(len(history) + 1, config.epochs + 1):
        if stale >= config.patience:
            break
        started = time.perf_counter()
        seed_everything(config.seed + epoch)
        train_loader.generator.manual_seed(config.seed + epoch)
        warmup = epoch <= warmup_epochs
        rate = config.head_lr
        if not warmup:
            base = config.cnn_lr if name == "cnn" else config.finetune_lr
            progress = (epoch - warmup_epochs - 1) / max(config.epochs - warmup_epochs - 1, 1)
            rate = base * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
        optimizer.param_groups[0]["lr"] = rate
        torch.cuda.reset_peak_memory_stats()
        set_training_phase(model, name, warmup)
        training = run_epoch(model, train_loader, criterion, scaler, optimizer)
        model.eval()
        validation = run_epoch(model, validation_loader, criterion)
        torch.cuda.synchronize()
        row = {
            "epoch": epoch, "phase": "warmup" if warmup else "full", "learning_rate": rate,
            "train_loss": training["loss"], "train_accuracy": training["accuracy"],
            **{f"val_{key}": value for key, value in validation.items()},
            "epoch_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        history.append(row)
        improved = best is None or row["val_macro_f1"] > best["val_macro_f1"]
        if improved:
            best, stale = row, 0
            save_checkpoint({"model": model.state_dict(), "metadata": metadata, "best": best}, best_file)
        elif not warmup:
            stale += 1
        save_checkpoint({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "metadata": metadata, "history": history, "best": best, "stale": stale,
        }, latest)
        export_history()
        print(f"{name} epoch {epoch}/{config.epochs} {row['phase']} lr={rate:.3g} "
              f"loss={row['train_loss']:.4f}/{row['val_loss']:.4f} "
              f"accuracy={row['train_accuracy']:.4f}/{row['val_accuracy']:.4f} "
              f"val_macro_f1={row['val_macro_f1']:.4f} "
              f"{row['epoch_seconds']:.1f}s reserved={row['peak_reserved_bytes'] / 2**30:.2f}GiB",
              flush=True)
    summary = {
        **metadata, "epochs": len(history), "best": best,
        "training_seconds": sum(row["epoch_seconds"] for row in history),
        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in history),
        "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in history),
        "stopped_early": stale >= config.patience and len(history) < config.epochs,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("architecture", choices=ARCHITECTURES)
    parser.add_argument("--root", type=Path, default=Path("data/neu/original/NEU-DET"))
    parser.add_argument("--manifest", type=Path, default=Path("results/task03/splits/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/task03"))
    parser.add_argument("--checkpoints", type=Path, default=Path("models/task03"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    for key, default in asdict(Config()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    config = Config(**{key: getattr(args, key) for key in asdict(Config())})
    train(args.architecture, config, args.root, args.manifest, args.output / args.architecture,
          args.checkpoints / args.architecture, resume=args.resume, smoke=args.smoke)
