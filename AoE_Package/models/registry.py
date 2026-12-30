"""Validated lazy registry for all final-project 2D models."""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch.nn as nn

from ._common import validate_inputs


MODEL_NAMES = (
    "mlp",
    "lenet",
    "resnet18",
    "resnet50",
    "vgg16_bn",
    "vgg19_bn",
    "vit_b_16",
    "vit_l_16",
    "flyvision_base",
    "flyvision_large",
)

CHECKPOINT_FILENAMES = {
    "lenet": "lenet.pt",
    "resnet18": "resnet18.pt",
    "resnet50": "resnet50.pth",
    "vgg16_bn": "vgg16_bn.pth",
    "vgg19_bn": "vgg19_bn.pth",
    "vit_b_16": "vit_b_16.pth",
    "vit_l_16": "vit_l_16.pth",
    "flyvision_base": "flyvision_base.pt",
    "flyvision_large": "flyvision_large.pt",
}

DEFAULT_CHECKPOINT_DIR = (
    Path(__file__).resolve().parents[1] / "checkpoints" / "imagenet"
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _manifest_status(
    checkpoint_dir: Path,
    checkpoint_path: Path,
    filename: str,
    model_name: str,
    observed_hash: str,
) -> dict[str, Any]:
    """Verify a packaged checkpoint when its directory carries a manifest."""

    manifest_path = checkpoint_dir / "manifest.json"
    if not manifest_path.is_file():
        return {
            "checkpoint_manifest_verified": False,
            "checkpoint_manifest_path": None,
            "checkpoint_manifest_warning": (
                "manifest.json was not present; the checkpoint schema is still "
                "validated, but its SHA256 is not authenticated by a package manifest"
            ),
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read checkpoint manifest {manifest_path}: {error}"
        ) from error
    if not isinstance(manifest, Mapping) or "schema_version" not in manifest:
        raise ValueError(
            f"Checkpoint manifest must be an object with schema_version: {manifest_path}"
        )
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ValueError(
            f"Checkpoint manifest must contain a 'files' mapping: {manifest_path}"
        )
    entry = files.get(filename)
    if not isinstance(entry, Mapping):
        raise RuntimeError(
            f"Checkpoint manifest has no entry for {filename!r}: {manifest_path}"
        )

    expected_hash = entry.get("sha256")
    if not isinstance(expected_hash, str) or not _SHA256_PATTERN.fullmatch(
        expected_hash.lower()
    ):
        raise ValueError(
            f"Manifest entry {filename!r} has an invalid sha256: {manifest_path}"
        )
    expected_size = entry.get("size_bytes")
    if type(expected_size) is not int or expected_size < 1:
        raise ValueError(
            f"Manifest entry {filename!r} has invalid size_bytes: {manifest_path}"
        )
    if entry.get("model") != model_name:
        raise RuntimeError(
            f"Manifest entry {filename!r} declares model={entry.get('model')!r}; "
            f"expected {model_name!r}"
        )
    if "provenance" not in entry and "source_kind" not in entry:
        raise ValueError(
            f"Manifest entry {filename!r} has no provenance/source_kind field: "
            f"{manifest_path}"
        )

    observed_size = checkpoint_path.stat().st_size
    if observed_size != expected_size:
        raise RuntimeError(
            f"Checkpoint size mismatch for {checkpoint_path}: expected "
            f"{expected_size}, found {observed_size}"
        )
    if observed_hash != expected_hash.lower():
        raise RuntimeError(
            f"Checkpoint SHA256 mismatch for {checkpoint_path}: expected "
            f"{expected_hash.lower()}, found {observed_hash}"
        )
    return {
        "checkpoint_manifest_verified": True,
        "checkpoint_manifest_path": str(manifest_path.resolve()),
        "checkpoint_manifest_warning": None,
    }


def build_model(
    name: str,
    in_channels: int = 20,
    *,
    num_outputs: int,
    initialization: str = "fresh",
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build one exact architecture without making any network request.

    ``num_outputs`` is deliberately required: use 1 for scalar regression or a
    binary logit, 2 for a two-logit classifier, and so on.
    """

    if not isinstance(name, str) or name not in MODEL_NAMES:
        raise KeyError(f"Unknown model {name!r}; choices={MODEL_NAMES}")
    validate_inputs(
        in_channels,
        num_outputs,
        initialization,
        imagenet_available=name != "mlp",
    )
    if not isinstance(checkpoint_dir, (str, Path)):
        raise TypeError(
            "checkpoint_dir must be a string or pathlib.Path, found "
            f"{type(checkpoint_dir).__name__}"
        )

    checkpoint_path: Path | None = None
    directory: Path | None = None
    filename: str | None = None
    if initialization == "imagenet":
        directory = Path(checkpoint_dir).expanduser()
        filename = CHECKPOINT_FILENAMES[name]
        checkpoint_path = directory / filename
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Missing local ImageNet checkpoint for {name}: {checkpoint_path}. "
                f"Expected filename {filename!r}; no network download is attempted."
            )

    module = importlib.import_module(f"{__package__}.{name}")
    builder = getattr(module, "build_model", None)
    if not callable(builder) or builder.__module__ != module.__name__:
        raise RuntimeError(
            f"Model module {module.__name__} does not own a build_model factory"
        )
    model, report = builder(
        in_channels=in_channels,
        num_outputs=num_outputs,
        initialization=initialization,
        checkpoint_path=checkpoint_path,
    )
    if not isinstance(model, nn.Module) or not isinstance(report, dict):
        raise TypeError(
            f"Invalid builder result from {module.__name__}; expected (nn.Module, dict)"
        )

    if initialization == "imagenet":
        assert directory is not None and filename is not None and checkpoint_path is not None
        checkpoint_hash = report.get("source_checkpoint_sha256")
        if not isinstance(checkpoint_hash, str):
            raise RuntimeError(f"Builder for {name} did not report a checkpoint SHA256")
        report.update(
            _manifest_status(
                directory,
                checkpoint_path,
                filename,
                name,
                checkpoint_hash,
            )
        )
    else:
        report.update(
            {
                "checkpoint_manifest_verified": None,
                "checkpoint_manifest_path": None,
                "checkpoint_manifest_warning": None,
            }
        )
    json.dumps(report)
    return model, report
