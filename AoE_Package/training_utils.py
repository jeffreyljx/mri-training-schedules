"""Small, dependency-light helpers shared by the classroom notebooks.

The notebooks keep their data preparation, training, and evaluation code
visible to students.  This module only centralizes safe checkpoint loading and
the random-number-generator state needed for exact resume behavior.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_torch_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load one of the notebook's own checkpoints onto CPU.

    ``weights_only=False`` is required because a resume checkpoint contains
    Python and NumPy RNG states in addition to tensors.  Only open checkpoints
    created by these notebooks (never an untrusted upload).
    """

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch versions predating the weights_only argument.
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a checkpoint dictionary at {path}")
    return payload


def capture_rng_state() -> dict[str, Any]:
    """Capture all RNG streams used by a notebook training run."""

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore a state produced by :func:`capture_rng_state`."""

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        for index, cuda_state in enumerate(
            state["torch_cuda"][: torch.cuda.device_count()]
        ):
            torch.cuda.set_rng_state(cuda_state, device=index)
