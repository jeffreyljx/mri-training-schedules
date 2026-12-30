"""Shared, local-only construction and ImageNet transfer helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


IMAGE_SIZE = 224
INITIALIZATIONS = ("fresh", "imagenet")


def validate_inputs(
    in_channels: int,
    num_outputs: int,
    initialization: str,
    *,
    imagenet_available: bool = True,
) -> None:
    if type(in_channels) is not int or in_channels < 1:
        raise ValueError(
            f"in_channels must be a positive integer, found {in_channels!r}"
        )
    if type(num_outputs) is not int or num_outputs < 1:
        raise ValueError(
            f"num_outputs must be a positive integer, found {num_outputs!r}"
        )
    if initialization not in INITIALIZATIONS:
        raise ValueError(
            f"initialization must be one of {INITIALIZATIONS}, "
            f"found {initialization!r}"
        )
    if initialization == "imagenet" and not imagenet_available:
        raise ValueError(
            "MLP ImageNet initialization is unavailable because the course "
            "ImageNet suite does not contain a pretrained MLP; use "
            "initialization='fresh'"
        )


def require_checkpoint(checkpoint_path: Path | None, model_name: str) -> Path:
    if checkpoint_path is None:
        raise ValueError(
            f"checkpoint_path is required for ImageNet-initialized {model_name}"
        )
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing local ImageNet checkpoint for {model_name}: {path}. "
            "No network download is attempted."
        )
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_torch_file(path: Path) -> Any:
    """Load tensor-only checkpoints, including the NumPy RNG data in course files."""

    numpy_core = getattr(np, "_core", None)
    if numpy_core is None:
        numpy_core = np.core
    safe_globals = (
        numpy_core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype(np.uint32)),
    )
    try:
        with torch.serialization.safe_globals(safe_globals):
            return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(
            f"Could not safely load local checkpoint {path}: {error}"
        ) from error


def load_custom_checkpoint(path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    payload = load_torch_file(path)
    if not isinstance(payload, dict):
        raise ValueError(
            f"Custom checkpoint must be a dictionary, found "
            f"{type(payload).__name__} at {path}"
        )
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError(
            f"Custom checkpoint must contain a mapping named 'state_dict': {path}"
        )
    if not all(isinstance(key, str) for key in state_dict):
        raise TypeError(f"Checkpoint state_dict keys must all be strings: {path}")
    return payload, dict(state_dict)


def load_torchvision_checkpoint(path: Path, model: nn.Module, architecture: str) -> int:
    state_dict = load_torch_file(path)
    if not isinstance(state_dict, Mapping):
        raise ValueError(
            f"The {architecture} checkpoint must be a raw torchvision state "
            f"dictionary: {path}"
        )
    non_tensors = [
        key
        for key, value in state_dict.items()
        if not isinstance(key, str) or not torch.is_tensor(value)
    ]
    if non_tensors:
        raise ValueError(
            f"The {architecture} checkpoint is not a raw tensor state dictionary; "
            f"invalid entries={non_tensors[:8]} at {path}"
        )
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            f"The local checkpoint does not exactly match {architecture}: {path}\n{error}"
        ) from error
    return len(state_dict)


def validate_imagenet_metadata(
    payload: Mapping[str, Any],
    expected_args: Mapping[str, Any],
    checkpoint_path: Path,
    *,
    require_class_mapping: bool = True,
) -> None:
    args = payload.get("args")
    if not isinstance(args, Mapping):
        raise ValueError(
            f"ImageNet checkpoint has no dictionary argument metadata: "
            f"{checkpoint_path}"
        )
    differences = {
        key: {"expected": expected, "observed": args.get(key)}
        for key, expected in expected_args.items()
        if args.get(key) != expected
    }
    if differences:
        raise RuntimeError(
            f"ImageNet checkpoint architecture mismatch at {checkpoint_path}: "
            f"{differences}"
        )

    if require_class_mapping:
        class_to_idx = payload.get("class_to_idx")
        valid_mapping = (
            isinstance(class_to_idx, Mapping)
            and len(class_to_idx) == 1000
            and all(type(value) is int for value in class_to_idx.values())
            and set(class_to_idx.values()) == set(range(1000))
        )
        if not valid_mapping:
            raise RuntimeError(
                "ImageNet checkpoint must contain a one-to-one 1,000-class "
                f"class_to_idx mapping: {checkpoint_path}"
            )


def validate_source_state(
    source: Mapping[str, Any],
    target: Mapping[str, torch.Tensor],
    source_shape_overrides: Mapping[str, tuple[int, ...]],
    checkpoint_path: Path,
) -> None:
    if set(source) != set(target):
        missing = sorted(set(target) - set(source))
        unexpected = sorted(set(source) - set(target))
        raise RuntimeError(
            f"ImageNet checkpoint key mismatch at {checkpoint_path}: "
            f"missing={missing}, unexpected={unexpected}"
        )

    mismatched: dict[str, dict[str, Any]] = {}
    for key, target_value in target.items():
        source_value = source[key]
        if not torch.is_tensor(source_value):
            raise TypeError(
                f"Checkpoint value {key!r} is not a tensor at {checkpoint_path}"
            )
        expected_shape = source_shape_overrides.get(key, tuple(target_value.shape))
        if tuple(source_value.shape) != expected_shape:
            mismatched[key] = {
                "expected_shape": list(expected_shape),
                "observed_shape": list(source_value.shape),
            }
        elif source_value.dtype != target_value.dtype:
            mismatched[key] = {
                "expected_dtype": str(target_value.dtype),
                "observed_dtype": str(source_value.dtype),
            }
    if mismatched:
        raise RuntimeError(
            f"ImageNet checkpoint tensor mismatch at {checkpoint_path}: {mismatched}"
        )


def checkpoint_source_accuracy(
    payload: Mapping[str, Any], checkpoint_path: Path
) -> str:
    try:
        best_top1 = float(payload["best_top1"])
        epoch = int(payload["epoch"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"ImageNet checkpoint lacks valid best_top1/epoch metadata: "
            f"{checkpoint_path}"
        ) from error
    if not (0.0 <= best_top1 <= 100.0) or epoch < 0:
        raise ValueError(
            f"ImageNet checkpoint has invalid best_top1/epoch metadata: "
            f"{checkpoint_path}"
        )
    return f"ImageNet-1K top-1 {best_top1:.3f}% at epoch {epoch}"


def inflate_rgb_conv_weight(weight: torch.Tensor, in_channels: int) -> torch.Tensor:
    """Expand an RGB kernel while preserving responses to repeated inputs."""

    if weight.ndim != 4 or weight.shape[1] != 3:
        raise ValueError(
            f"Expected an [out, 3, h, w] RGB kernel, found {tuple(weight.shape)}"
        )
    if type(in_channels) is not int or in_channels < 1:
        raise ValueError("in_channels must be a positive integer")
    return weight.sum(dim=1, keepdim=True).repeat(1, in_channels, 1, 1) / in_channels


def new_input_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    if conv.in_channels != 3 or conv.groups != 1:
        raise ValueError(
            "Only ordinary three-channel ImageNet stems can be expanded; "
            f"found in_channels={conv.in_channels}, groups={conv.groups}"
        )
    return nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=1,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )


def expanded_input_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    expanded = new_input_conv(conv, in_channels)
    with torch.no_grad():
        expanded.weight.copy_(inflate_rgb_conv_weight(conv.weight.detach(), in_channels))
        if conv.bias is not None:
            expanded.bias.copy_(conv.bias.detach())
    return expanded


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return trainable, total


def _report(
    *,
    model_name: str,
    architecture: str,
    source: str,
    source_accuracy: str,
    stem_adaptation: str,
    classifier_replacement: str,
    checkpoint_sha256: str | None,
    loaded_backbone_tensors: int | None,
    source_backbone_tensors: int | None,
    missing_keys: list[str],
    unexpected_keys: list[str],
    model: nn.Module,
) -> dict[str, Any]:
    trainable, total = parameter_counts(model)
    report: dict[str, Any] = {
        "model": model_name,
        "architecture": architecture,
        "source": source,
        "source_accuracy": source_accuracy,
        "stem_adaptation": stem_adaptation,
        "classifier_replacement": classifier_replacement,
        "source_checkpoint_sha256": checkpoint_sha256,
        "loaded_backbone_tensors": loaded_backbone_tensors,
        "source_backbone_tensors": source_backbone_tensors,
        "missing_keys": list(missing_keys),
        "unexpected_keys": list(unexpected_keys),
        "trainable_parameters": trainable,
        "total_parameters": total,
    }
    # Keep this guarantee close to report construction rather than relying on callers.
    json.dumps(report)
    return report


def fresh_report(
    *,
    model_name: str,
    architecture: str,
    stem_description: str,
    classifier_description: str,
    model: nn.Module,
) -> dict[str, Any]:
    return _report(
        model_name=model_name,
        architecture=architecture,
        source="fresh random initialization (seeded by the training notebook)",
        source_accuracy="not applicable",
        stem_adaptation=stem_description,
        classifier_replacement=classifier_description,
        checkpoint_sha256=None,
        loaded_backbone_tensors=0,
        source_backbone_tensors=0,
        missing_keys=[],
        unexpected_keys=[],
        model=model,
    )


def imagenet_report(
    *,
    model_name: str,
    architecture: str,
    checkpoint_path: Path,
    source_accuracy: str,
    stem_description: str,
    classifier_description: str,
    model: nn.Module,
    loaded_backbone_tensors: int | None,
    source_backbone_tensors: int | None,
    missing_keys: list[str] | None = None,
    unexpected_keys: list[str] | None = None,
) -> dict[str, Any]:
    return _report(
        model_name=model_name,
        architecture=architecture,
        source=str(checkpoint_path.resolve()),
        source_accuracy=source_accuracy,
        stem_adaptation=stem_description,
        classifier_replacement=classifier_description,
        checkpoint_sha256=sha256_file(checkpoint_path),
        loaded_backbone_tensors=loaded_backbone_tensors,
        source_backbone_tensors=source_backbone_tensors,
        missing_keys=[] if missing_keys is None else missing_keys,
        unexpected_keys=[] if unexpected_keys is None else unexpected_keys,
        model=model,
    )
