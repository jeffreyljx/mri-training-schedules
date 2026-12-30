"""Exact FlyVision Large final-project architecture and checkpoint adapter."""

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


class FlyVisionLarge(FlyVisionModel):
    def __init__(self, in_channels: int, num_outputs: int) -> None:
        super().__init__(
            in_channels=in_channels,
            num_outputs=num_outputs,
            widths=(96, 192, 384),
            recurrent_steps=(1, 2, 2),
            embedding_dim=768,
            stem_surround_mode="local",
            stem_surround_kernel_size=7,
            stem_preserve_low_frequency=True,
            stage_blocks=(2, 2, 2, 2),
        )


def build_model(
    *,
    in_channels: int,
    num_outputs: int,
    initialization: str,
    checkpoint_path: Path | None = None,
) -> tuple[nn.Module, dict]:
    validate_inputs(in_channels, num_outputs, initialization)
    model = FlyVisionLarge(in_channels, num_outputs)
    architecture = (
        "FlyVision large/local-k7-lowfreq/blocks-2-2-2-2 "
        "(widths 96/192/384, embedding 768)"
    )
    classifier = f"768->{num_outputs} newly initialized linear layer"
    if initialization == "fresh":
        return model, fresh_report(
            model_name="flyvision_large",
            architecture=architecture,
            stem_description=(
                f"native random {in_channels}-channel ON, OFF, and "
                "low-frequency stems"
            ),
            classifier_description=classifier,
            model=model,
        )

    path = require_checkpoint(checkpoint_path, "flyvision_large")
    payload, source = load_custom_checkpoint(path)
    validate_imagenet_metadata(
        payload,
        {
            "model": "flyvision",
            "preset": "large",
            "in_channels": 3,
            "fly_stem_surround_mode": "local",
            "fly_stem_surround_kernel_size": 7,
            "fly_stem_preserve_low_frequency": True,
            "fly_stage_blocks": [2, 2, 2, 2],
        },
        path,
    )
    validate_source_state(
        source,
        model.state_dict(),
        {
            "stem.on_conv.0.weight": (48, 3, 5, 5),
            "stem.off_conv.0.weight": (48, 3, 5, 5),
            "stem.low_frequency_conv.weight": (96, 3, 5, 5),
            "classifier.weight": (1000, 768),
            "classifier.bias": (1000,),
        },
        path,
    )
    for key in (
        "stem.on_conv.0.weight",
        "stem.off_conv.0.weight",
        "stem.low_frequency_conv.weight",
    ):
        source[key] = inflate_rgb_conv_weight(source[key], in_channels)
    source.pop("classifier.weight")
    source.pop("classifier.bias")
    result = model.load_state_dict(source, strict=False)
    expected_missing = {"classifier.weight", "classifier.bias"}
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise RuntimeError(
            "Incomplete FlyVision Large ImageNet transfer: "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    report = imagenet_report(
        model_name="flyvision_large",
        architecture=architecture,
        checkpoint_path=path,
        source_accuracy=checkpoint_source_accuracy(payload, path),
        stem_description=(
            f"inflated ON, OFF, and low-frequency stems 3->{in_channels} channels "
            f"by repeating the RGB-kernel sum / {in_channels}"
        ),
        classifier_description=classifier,
        model=model,
        loaded_backbone_tensors=len(source),
        source_backbone_tensors=len(payload["state_dict"]) - 2,
        missing_keys=list(result.missing_keys),
        unexpected_keys=list(result.unexpected_keys),
    )
    return model, report
