"""Torchvision ViT-B/16 with local-only ImageNet initialization."""

from __future__ import annotations

from pathlib import Path

import torch.nn as nn
from torchvision.models import vit_b_16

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
    model = vit_b_16(weights=None)
    architecture = "torchvision ViT-B/16"
    stem = model.conv_proj
    head = model.heads.head
    if not isinstance(stem, nn.Conv2d) or not isinstance(head, nn.Linear):
        raise TypeError("Unexpected torchvision ViT-B/16 architecture")

    if initialization == "fresh":
        model.conv_proj = new_input_conv(stem, in_channels)
        model.heads.head = nn.Linear(head.in_features, num_outputs)
        return model, fresh_report(
            model_name="vit_b_16",
            architecture=architecture,
            stem_description=(
                f"native random 3->{in_channels} channel replacement patch projection"
            ),
            classifier_description=(
                f"{head.in_features}->{num_outputs} newly initialized linear layer"
            ),
            model=model,
        )

    path = require_checkpoint(checkpoint_path, "vit_b_16")
    load_torchvision_checkpoint(path, model, architecture)
    model.conv_proj = expanded_input_conv(stem, in_channels)
    model.heads.head = nn.Linear(head.in_features, num_outputs)
    report = imagenet_report(
        model_name="vit_b_16",
        architecture=architecture,
        checkpoint_path=path,
        source_accuracy="ImageNet-1K top-1 81.072%",
        stem_description=(
            f"inflated patch projection 3->{in_channels} channels by repeating "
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

