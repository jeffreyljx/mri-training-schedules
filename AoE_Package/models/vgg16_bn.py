"""Torchvision VGG16-BN with local-only ImageNet initialization."""

from __future__ import annotations

from pathlib import Path

import torch.nn as nn
from torchvision.models import vgg16_bn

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
    # weights=... makes torchvision disable VGG's second initialization pass.
    # init_weights=False keeps fresh and pretrained runs on that same RNG path.
    model = vgg16_bn(weights=None, init_weights=False)
    architecture = "torchvision VGG16-BN"
    stem = model.features[0]
    head = model.classifier[-1]
    if not isinstance(stem, nn.Conv2d) or not isinstance(head, nn.Linear):
        raise TypeError("Unexpected torchvision VGG16-BN architecture")

    if initialization == "fresh":
        model.features[0] = new_input_conv(stem, in_channels)
        model.classifier[-1] = nn.Linear(head.in_features, num_outputs)
        return model, fresh_report(
            model_name="vgg16_bn",
            architecture=architecture,
            stem_description=(
                f"native random 3->{in_channels} channel replacement convolution"
            ),
            classifier_description=(
                f"{head.in_features}->{num_outputs} newly initialized linear layer"
            ),
            model=model,
        )

    path = require_checkpoint(checkpoint_path, "vgg16_bn")
    load_torchvision_checkpoint(path, model, architecture)
    model.features[0] = expanded_input_conv(stem, in_channels)
    model.classifier[-1] = nn.Linear(head.in_features, num_outputs)
    report = imagenet_report(
        model_name="vgg16_bn",
        architecture=architecture,
        checkpoint_path=path,
        source_accuracy="ImageNet-1K top-1 73.360%",
        stem_description=(
            f"inflated first convolution 3->{in_channels} channels by repeating "
            f"the RGB-kernel sum / {in_channels}"
        ),
        classifier_description=(
            f"{head.in_features}->{num_outputs} newly initialized linear layer"
        ),
        model=model,
        loaded_backbone_tensors=None,
        source_backbone_tensors=None,
    )
    return model, report

