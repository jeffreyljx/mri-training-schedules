"""Exact FlyVision Base final-project architecture and checkpoint adapter."""

from __future__ import annotations

from pathlib import Path

import torch.nn as nn

from ._common import (
    checkpoint_source_accuracy,
    fresh_report,
    imagenet_report,
    inflate_rgb_conv_weight,
    load_custom_checkpoint,
    require_checkpoint,
    validate_imagenet_metadata,
    validate_inputs,
    validate_source_state,
)
from ._flyvision import FlyVisionModel


class FlyVisionBase(FlyVisionModel):
    def __init__(self, in_channels: int, num_outputs: int) -> None:
        super().__init__(
            in_channels=in_channels,
            num_outputs=num_outputs,
            widths=(64, 128, 256),
            recurrent_steps=(1, 2, 2),
            embedding_dim=512,
            stem_surround_mode="global",
            stem_surround_kernel_size=7,
            stem_preserve_low_frequency=False,
            stage_blocks=(1, 1, 1, 0),
        )


def build_model(
    *,
    in_channels: int,
    num_outputs: int,
    initialization: str,
    checkpoint_path: Path | None = None,
) -> tuple[nn.Module, dict]:
    validate_inputs(in_channels, num_outputs, initialization)
    model = FlyVisionBase(in_channels, num_outputs)
    architecture = (
        "FlyVision base/global/blocks-1-1-1-0 "
        "(widths 64/128/256, embedding 512)"
    )
    classifier = f"512->{num_outputs} newly initialized linear layer"
    if initialization == "fresh":
        return model, fresh_report(
            model_name="flyvision_base",
            architecture=architecture,
            stem_description=(
                f"native random {in_channels}-channel ON and OFF stems"
            ),
            classifier_description=classifier,
            model=model,
        )

    path = require_checkpoint(checkpoint_path, "flyvision_base")
    payload, source = load_custom_checkpoint(path)
    validate_imagenet_metadata(
        payload,
        {"model": "flyvision", "preset": "base", "in_channels": 3},
        path,
    )
    validate_source_state(
        source,
        model.state_dict(),
        {
            "stem.on_conv.0.weight": (32, 3, 5, 5),
            "stem.off_conv.0.weight": (32, 3, 5, 5),
            "classifier.weight": (1000, 512),
            "classifier.bias": (1000,),
        },
        path,
    )
    for key in ("stem.on_conv.0.weight", "stem.off_conv.0.weight"):
        source[key] = inflate_rgb_conv_weight(source[key], in_channels)
    source.pop("classifier.weight")
    source.pop("classifier.bias")
    result = model.load_state_dict(source, strict=False)
    expected_missing = {"classifier.weight", "classifier.bias"}
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise RuntimeError(
            "Incomplete FlyVision Base ImageNet transfer: "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    report = imagenet_report(
        model_name="flyvision_base",
        architecture=architecture,
        checkpoint_path=path,
        source_accuracy=checkpoint_source_accuracy(payload, path),
        stem_description=(
            f"inflated ON and OFF stems 3->{in_channels} channels by repeating "
            f"the RGB-kernel sum / {in_channels}"
        ),
        classifier_description=classifier,
        model=model,
        loaded_backbone_tensors=len(source),
        source_backbone_tensors=len(payload["state_dict"]) - 2,
        missing_keys=list(result.missing_keys),
        unexpected_keys=list(result.unexpected_keys),
    )
    return model, report

