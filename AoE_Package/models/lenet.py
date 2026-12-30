"""Course LeNet-5 baseline and its local ImageNet transfer loader."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import (
    IMAGE_SIZE,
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


class LeNet5Model(nn.Module):
    """Exact benchmark LeNet structure, extended to 224 x 224 inputs."""

    def __init__(
        self,
        in_channels: int,
        image_size: int = IMAGE_SIZE,
        num_outputs: int = 1000,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        spatial = (image_size - 4) // 2
        spatial = (spatial - 4) // 2
        if spatial <= 0:
            raise ValueError("image_size is too small for this LeNet")
        self.feature_map_size = int(spatial)
        self.fc1 = nn.Linear(16 * spatial * spatial, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_outputs)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def build_model(
    *,
    in_channels: int,
    num_outputs: int,
    initialization: str,
    checkpoint_path: Path | None = None,
) -> tuple[nn.Module, dict]:
    validate_inputs(in_channels, num_outputs, initialization)
    model = LeNet5Model(in_channels, IMAGE_SIZE, num_outputs)
    architecture = "course LeNet5Model (image_size=224)"
    classifier = f"84->{num_outputs} newly initialized linear layer"
    if initialization == "fresh":
        return model, fresh_report(
            model_name="lenet",
            architecture=architecture,
            stem_description=f"native random {in_channels}-channel first convolution",
            classifier_description=classifier,
            model=model,
        )

    path = require_checkpoint(checkpoint_path, "lenet")
    payload, source = load_custom_checkpoint(path)
    validate_imagenet_metadata(
        payload,
        {"model": "lenet", "in_channels": 3, "image_size": IMAGE_SIZE},
        path,
    )
    validate_source_state(
        source,
        model.state_dict(),
        {
            "conv1.weight": (6, 3, 5, 5),
            "fc3.weight": (1000, 84),
            "fc3.bias": (1000,),
        },
        path,
    )
    source["conv1.weight"] = inflate_rgb_conv_weight(
        source["conv1.weight"], in_channels
    )
    source.pop("fc3.weight")
    source.pop("fc3.bias")
    result = model.load_state_dict(source, strict=False)
    expected_missing = {"fc3.weight", "fc3.bias"}
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise RuntimeError(
            "Incomplete LeNet ImageNet transfer: "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    report = imagenet_report(
        model_name="lenet",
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
        source_backbone_tensors=len(payload["state_dict"]) - 2,
        missing_keys=list(result.missing_keys),
        unexpected_keys=list(result.unexpected_keys),
    )
    return model, report
