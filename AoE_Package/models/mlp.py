"""Course MLP baseline for 224 x 224 inputs."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import IMAGE_SIZE, fresh_report, validate_inputs


class MLPModel(nn.Module):
    """Exact benchmark MLP with hidden widths 128 and 64."""

    def __init__(
        self,
        in_channels: int,
        image_size: int = IMAGE_SIZE,
        num_outputs: int = 1000,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.fc1 = nn.Linear(in_channels * image_size * image_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_outputs)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
    del checkpoint_path
    validate_inputs(
        in_channels,
        num_outputs,
        initialization,
        imagenet_available=False,
    )
    model = MLPModel(in_channels, IMAGE_SIZE, num_outputs)
    report = fresh_report(
        model_name="mlp",
        architecture="course MLPModel (image_size=224; hidden widths 128/64)",
        stem_description=(
            f"no convolutional stem; flattened {in_channels}x224x224 input"
        ),
        classifier_description=f"64->{num_outputs} newly initialized linear layer",
        model=model,
    )
    return model, report

