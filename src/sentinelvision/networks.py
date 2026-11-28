"""SentinelVision classifiers and transfer-learning phase controls."""
from torch import nn
from torchvision import models


class SurfaceCNN(nn.Sequential):
    def __init__(self, classes: int = 6):
        layers = []
        for inputs, outputs in ((1, 16), (16, 32), (32, 64), (64, 128)):
            layers.extend([
                nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
        layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, classes)])
        super().__init__(*layers)


WEIGHTS = {
    "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
    "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
}
ARCHITECTURES = ("cnn", *WEIGHTS)


def build_model(name: str, *, pretrained: bool = True) -> nn.Module:
    if name == "cnn":
        return SurfaceCNN()
    weights = WEIGHTS[name] if pretrained else None
    if name == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 6)
    else:
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 6)
    return model


def set_training_phase(model: nn.Module, name: str, warmup: bool) -> None:
    model.requires_grad_(not warmup)
    model.train(not warmup)
    if warmup:
        head = model.fc if name == "resnet18" else model.classifier
        head.requires_grad_(True)
        head.train()


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {
        "parameters": sum(value.numel() for value in model.parameters()),
        "trainable": sum(value.numel() for value in model.parameters() if value.requires_grad),
    }
