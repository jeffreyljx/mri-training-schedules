"""Torchvision ResNet-18 with the course checkpoint transfer protocol."""

from __future__ import annotations

from pathlib import Path

import torch.nn as nn
from torchvision.models import resnet18

from ._common import (
    checkpoint_source_accuracy,
    fresh_report,
    imagenet_report,
    inflate_rgb_conv_weight,
    load_custom_checkpoint,
    new_input_conv,
    require_checkpoint,
    validate_imagenet_metadata,
    validate_inputs,
    validate_source_state,
)


def _architecture(in_channels: int, num_outputs: int) -> nn.Module:
    model = resnet18(weights=None)
    if not isinstance(model.conv1, nn.Conv2d):
        raise TypeError("Unexpected torchvision ResNet-18 input stem")
    model.conv1 = new_input_conv(model.conv1, in_channels)
    if not isinstance(model.fc, nn.Linear):
        raise TypeError("Unexpected torchvision ResNet-18 classifier")
    model.fc = nn.Linear(model.fc.in_features, num_outputs)
    return model


def build_model(
    *,
    in_channels: int,
    num_outputs: int,
    initialization: str,
    checkpoint_path: Path | None = None,
) -> tuple[nn.Module, dict]:
    validate_inputs(in_channels, num_outputs, initialization)
    model = _architecture(in_channels, num_outputs)
    architecture = "torchvision ResNet-18"
    classifier = f"512->{num_outputs} newly initialized linear layer"
    if initialization == "fresh":
        return model, fresh_report(
            model_name="resnet18",
            architecture=architecture,
            stem_description=(
                f"native random 3->{in_channels} channel replacement convolution"
            ),
            classifier_description=classifier,
            model=model,
        )

    path = require_checkpoint(checkpoint_path, "resnet18")
    payload, wrapped_source = load_custom_checkpoint(path)
    validate_imagenet_metadata(
        payload,
        {"model": "resnet18", "in_channels": 3, "image_size": 224},
        path,
    )
    invalid_keys = sorted(
        key for key in wrapped_source if not key.startswith("model.")
    )
    if invalid_keys:
        raise RuntimeError(
            "ResNet-18 checkpoint keys must use the 'model.' wrapper prefix; "
            f"invalid={invalid_keys[:8]} at {path}"
        )
    source = {
        key.removeprefix("model."): value
        for key, value in wrapped_source.items()
    }
    validate_source_state(
        source,
        model.state_dict(),
        {
            "conv1.weight": (64, 3, 7, 7),
            "fc.weight": (1000, 512),
            "fc.bias": (1000,),
        },
        path,
    )
    source["conv1.weight"] = inflate_rgb_conv_weight(
        source["conv1.weight"], in_channels
    )
    source.pop("fc.weight")
    source.pop("fc.bias")
    result = model.load_state_dict(source, strict=False)
    expected_missing = {"fc.weight", "fc.bias"}
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise RuntimeError(
            "Incomplete ResNet-18 ImageNet transfer: "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    report = imagenet_report(
        model_name="resnet18",
        architecture=architecture,
        checkpoint_path=path,
        source_accuracy=checkpoint_source_accuracy(payload, path),
        stem_description=(
            f"inflated conv1 3->{in_channels} channels by repeating the "
            f"RGB-kernel sum / {in_channels}"
        ),
        classifier_description=classifier,
        model=model,
        loaded_backbone_tensors=len(source),
        source_backbone_tensors=len(wrapped_source) - 2,
        missing_keys=list(result.missing_keys),
        unexpected_keys=list(result.unexpected_keys),
    )
    return model, report

