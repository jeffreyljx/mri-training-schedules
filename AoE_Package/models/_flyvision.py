"""Shared exact FlyVision blocks used by the base and large course models."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNormAct(nn.Sequential):
    """Conv2d -> GroupNorm -> SiLU block from the benchmark implementation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
    ) -> None:
        padding = kernel_size // 2
        groups = min(8, out_channels)
        while out_channels % groups != 0:
            groups -= 1
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )


def flyvision_motif_adjacency() -> torch.Tensor:
    return torch.tensor(
        [
            [0.35, 0.00, 0.20, 0.80],
            [0.00, 0.35, 0.20, 0.80],
            [-0.45, -0.45, 0.20, -0.55],
            [0.10, 0.10, -0.15, 0.25],
        ],
        dtype=torch.float32,
    )


class SignedPopulationMixer(nn.Module):
    def __init__(self, channels: int, trainable_magnitudes: bool = True) -> None:
        super().__init__()
        if channels % 4 != 0:
            raise ValueError("channels must be divisible by 4")
        self.population_channels = channels // 4
        adjacency = flyvision_motif_adjacency()
        self.register_buffer("sign", torch.sign(adjacency))
        raw_magnitude = torch.log(torch.expm1(adjacency.abs().clamp_min(1e-6)))
        if trainable_magnitudes:
            self.raw_magnitude = nn.Parameter(raw_magnitude)
        else:
            self.register_buffer("raw_magnitude", raw_magnitude)
        self.source_transforms = nn.ModuleList(
            [
                nn.Conv2d(
                    self.population_channels,
                    self.population_channels,
                    kernel_size=3,
                    padding=1,
                    groups=self.population_channels,
                    bias=False,
                )
                for _ in range(4)
            ]
        )

    def signed_weights(self) -> torch.Tensor:
        return self.sign * F.softplus(self.raw_magnitude)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        populations = torch.chunk(x, 4, dim=1)
        transformed = [
            transform(population)
            for transform, population in zip(self.source_transforms, populations)
        ]
        weights = self.signed_weights()
        outputs = []
        for target in range(4):
            mixed = torch.zeros_like(transformed[0])
            for source in range(4):
                mixed = mixed + weights[source, target] * transformed[source]
            outputs.append(mixed)
        return torch.cat(outputs, dim=1)


class FlyRecurrentBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: int,
        stride: int = 1,
        recurrent_steps: int = 2,
        use_graph: bool = True,
        use_lateral_competition: bool = True,
        trainable_graph_magnitudes: bool = True,
    ) -> None:
        super().__init__()
        if channels % 4 != 0:
            raise ValueError("channels must be divisible by 4")
        if recurrent_steps < 1:
            raise ValueError("recurrent_steps must be >= 1")
        self.recurrent_steps = recurrent_steps
        self.use_lateral_competition = use_lateral_competition
        self.feedforward = ConvNormAct(in_channels, channels, 3, stride)
        self.recurrent = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.graph = (
            SignedPopulationMixer(
                channels, trainable_magnitudes=trainable_graph_magnitudes
            )
            if use_graph
            else None
        )
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        self.norm = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU(inplace=True)
        self.raw_alpha = nn.Parameter(torch.tensor(0.0))
        if use_lateral_competition:
            self.raw_gamma = nn.Parameter(torch.tensor(-1.5))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_alpha)

    def lateral_competition(self, h: torch.Tensor) -> torch.Tensor:
        if not self.use_lateral_competition:
            return h
        batch, channels, height, width = h.shape
        populations = h.view(batch, 4, channels // 4, height, width)
        population_mean = populations.mean(dim=2, keepdim=True)
        gamma = F.softplus(self.raw_gamma)
        return (populations - gamma * population_mean).view(
            batch, channels, height, width
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        drive = self.feedforward(x)
        h = self.lateral_competition(drive)
        for _ in range(self.recurrent_steps):
            graph_drive = self.graph(h) if self.graph is not None else 0.0
            proposal = self.act(self.norm(drive + self.recurrent(h) + graph_drive))
            proposal = self.lateral_competition(proposal)
            h = (1.0 - self.alpha) * h + self.alpha * proposal
        return h


class OnOffStem(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 16,
        surround_mode: str = "global",
        surround_kernel_size: int = 7,
        preserve_low_frequency: bool = False,
    ) -> None:
        super().__init__()
        if out_channels % 2 != 0:
            raise ValueError("out_channels must be even")
        if surround_mode not in ("global", "local"):
            raise ValueError("surround_mode must be 'global' or 'local'")
        if surround_mode == "local" and (
            surround_kernel_size % 2 == 0 or surround_kernel_size < 3
        ):
            raise ValueError("surround_kernel_size must be odd (>=3) for local mode")
        half = out_channels // 2
        self.on_conv = ConvNormAct(in_channels, half, kernel_size=5, stride=2)
        self.off_conv = ConvNormAct(in_channels, half, kernel_size=5, stride=2)
        self.surround_mode = surround_mode
        self.surround_kernel_size = surround_kernel_size
        if preserve_low_frequency:
            if surround_mode != "local":
                raise ValueError("preserve_low_frequency requires local surround mode")
            self.low_frequency_conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=5,
                stride=2,
                padding=2,
                bias=False,
            )
            nn.init.zeros_(self.low_frequency_conv.weight)
        else:
            self.low_frequency_conv = None

    def compute_surround(self, x: torch.Tensor) -> torch.Tensor:
        if self.surround_mode == "global":
            return x.mean(dim=(-2, -1), keepdim=True)
        if self.surround_mode == "local":
            padding = self.surround_kernel_size // 2
            padded_x = F.pad(x, (padding, padding, padding, padding), mode="reflect")
            return F.avg_pool2d(
                padded_x,
                kernel_size=self.surround_kernel_size,
                stride=1,
                padding=0,
            )
        raise ValueError(f"Unknown surround_mode: {self.surround_mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        surround = self.compute_surround(x)
        on = F.relu(x - surround)
        off = F.relu(surround - x)
        output = torch.cat([self.on_conv(on), self.off_conv(off)], dim=1)
        if self.low_frequency_conv is not None:
            output = output + self.low_frequency_conv(surround)
        return output


class FlyVisionModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_outputs: int = 1000,
        widths: Tuple[int, int, int] = (16, 32, 64),
        recurrent_steps: Tuple[int, int, int] = (1, 2, 2),
        embedding_dim: int = 64,
        use_graph: bool = True,
        use_lateral_competition: bool = True,
        trainable_graph_magnitudes: bool = True,
        stem_surround_mode: str = "global",
        stem_surround_kernel_size: int = 7,
        stem_preserve_low_frequency: bool = False,
        stage_blocks: Tuple[int, int, int, int] = (1, 1, 1, 0),
    ) -> None:
        super().__init__()
        if len(stage_blocks) != 4 or any(
            type(count) is not int for count in stage_blocks
        ):
            raise ValueError("stage_blocks must contain four integer block counts")
        if any(count < 1 for count in stage_blocks[:3]) or stage_blocks[3] < 0:
            raise ValueError(
                "stage_blocks requires three positive counts and a nonnegative "
                "fourth count"
            )
        w1, w2, w3 = widths
        s1, s2, s3 = recurrent_steps
        self.stage_blocks = stage_blocks
        self.stem = OnOffStem(
            in_channels,
            w1,
            surround_mode=stem_surround_mode,
            surround_kernel_size=stem_surround_kernel_size,
            preserve_low_frequency=stem_preserve_low_frequency,
        )
        block_kwargs = dict(
            use_graph=use_graph,
            use_lateral_competition=use_lateral_competition,
            trainable_graph_magnitudes=trainable_graph_magnitudes,
        )
        self.stage1 = FlyRecurrentBlock(
            w1, w1, stride=1, recurrent_steps=s1, **block_kwargs
        )
        self.stage2 = FlyRecurrentBlock(
            w1, w2, stride=2, recurrent_steps=s2, **block_kwargs
        )
        self.stage3 = FlyRecurrentBlock(
            w2, w3, stride=2, recurrent_steps=s3, **block_kwargs
        )
        self.stage1_shortcut, self.stage1_extra = self._make_residual_stack(
            w1, w1, 1, stage_blocks[0], s1, block_kwargs
        )
        self.stage2_shortcut, self.stage2_extra = self._make_residual_stack(
            w1, w2, 2, stage_blocks[1], s2, block_kwargs
        )
        self.stage3_shortcut, self.stage3_extra = self._make_residual_stack(
            w2, w3, 2, stage_blocks[2], s3, block_kwargs
        )
        final_width = w3
        if stage_blocks[3]:
            final_width = 2 * w3
            self.stage4 = FlyRecurrentBlock(
                w3, final_width, stride=2, recurrent_steps=s3, **block_kwargs
            )
            self.stage4_shortcut, self.stage4_extra = self._make_residual_stack(
                w3, final_width, 2, stage_blocks[3], s3, block_kwargs
            )
        else:
            self.stage4 = None
            self.stage4_shortcut = None
            self.stage4_extra = nn.ModuleList()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(final_width, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.SiLU(inplace=True),
        )
        self.classifier = nn.Linear(embedding_dim, num_outputs)

    @staticmethod
    def _make_residual_stack(
        in_channels: int,
        channels: int,
        stride: int,
        count: int,
        recurrent_steps: int,
        block_kwargs: dict,
    ) -> tuple[nn.Module | None, nn.ModuleList]:
        if count == 1:
            return None, nn.ModuleList()
        if stride == 1 and in_channels == channels:
            shortcut: nn.Module = nn.Identity()
        else:
            groups = min(8, channels)
            while channels % groups != 0:
                groups -= 1
            shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.GroupNorm(groups, channels),
            )
        extras = nn.ModuleList(
            FlyRecurrentBlock(
                channels,
                channels,
                stride=1,
                recurrent_steps=recurrent_steps,
                **block_kwargs,
            )
            for _ in range(count - 1)
        )
        return shortcut, extras

    @staticmethod
    def _forward_stage(
        x: torch.Tensor,
        first: FlyRecurrentBlock,
        shortcut: nn.Module | None,
        extras: nn.ModuleList,
    ) -> torch.Tensor:
        output = first(x)
        if shortcut is not None:
            output = output + shortcut(x)
        for block in extras:
            output = output + block(output)
        return output

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self._forward_stage(
            x, self.stage1, self.stage1_shortcut, self.stage1_extra
        )
        x = self._forward_stage(
            x, self.stage2, self.stage2_shortcut, self.stage2_extra
        )
        x = self._forward_stage(
            x, self.stage3, self.stage3_shortcut, self.stage3_extra
        )
        if self.stage4 is not None:
            x = self._forward_stage(
                x, self.stage4, self.stage4_shortcut, self.stage4_extra
            )
        return self.embedding(self.pool(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))
