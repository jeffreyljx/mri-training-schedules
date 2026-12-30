"""Torchvision ResNet-50 with local-only ImageNet initialization."""

from __future__ import annotations

from pathlib import Path

import torch.nn as nn
from torchvision.models import resnet50

from ._common import (
    expanded_input_conv,
    fresh_report,
    imagenet_report,
    load_torchvision_checkpoint,
    new_input_conv,
    require_checkpoint,
    validate_inputs,
)


def build_model(
    *,
    in_channels: int,
    num_outputs: int,
    initialization: str,
    checkpoint_path: Path | None = None,
) -> tuple[nn.Module, dict]:
    validate_inputs(in_channels, num_outputs, initialization)
    model = resnet50(weights=None)
    architecture = "torchvision ResNet-50"
    if not isinstance(model.conv1, nn.Conv2d) or not isinstance(model.fc, nn.Linear):
        raise TypeError("Unexpected torchvision ResNet-50 architecture")
    classifier_features = model.fc.in_features

    if initialization == "fresh":
        model.conv1 = new_input_conv(model.conv1, in_channels)
        model.fc = nn.Linear(classifier_features, num_outputs)
        return model, fresh_report(
            model_name="resnet50",
            architecture=architecture,
            stem_description=(
                f"native random 3->{in_channels} channel replacement convolution"
            ),
            classifier_description=(
                f"{classifier_features}->{num_outputs} newly initialized linear layer"
            ),
            model=model,
        )

    path = require_checkpoint(checkpoint_path, "resnet50")
    load_torchvision_checkpoint(path, model, architecture)
    model.conv1 = expanded_input_conv(model.conv1, in_channels)
    model.fc = nn.Linear(classifier_features, num_outputs)
    report = imagenet_report(
        model_name="resnet50",
        architecture=architecture,
        checkpoint_path=path,
        source_accuracy="ImageNet-1K top-1 80.858%",
        stem_description=(
            f"inflated conv1 3->{in_channels} channels by repeating the "
            f"RGB-kernel sum / {in_channels}"
        ),
        classifier_description=(
            f"{classifier_features}->{num_outputs} newly initialized linear layer"
        ),
        model=model,
        loaded_backbone_tensors=None,
        source_backbone_tensors=None,
    )
    return model, report

