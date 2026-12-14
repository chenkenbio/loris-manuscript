#!/usr/bin/env python3
"""Self-describing checkpoint I/O: ``state_dict`` + a config dict to rebuild it.

A checkpoint is a plain ``torch.save`` of::

    {
        "state_dict":     <model.state_dict()>,
        "model_class":    "loris_core.models.spliceai.SpliceAI",  # import path
        "config":         {...},   # kwargs to rebuild the model (its config_dict())
        "meta":           {...},   # free-form (objective, provenance, recipe, ...)
        "loris_version": "0.0.1",
    }

Ported from ``tsplice.utils.checkpoint`` (re-homed to loris_core). :func:`load_model`
reconstructs the model by importing ``model_class`` and calling
``cls.from_config(**config)`` -- so evaluation never needs to know which
architecture produced the checkpoint. Writes are atomic (temp file + ``os.replace``)
so an interrupted save never leaves a half-written ``best.pt``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import torch

import loris_core


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    """Write a torch payload atomically via a same-directory temporary file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    meta: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    """Save ``model`` to ``path`` with the config needed to rebuild it.

    Parameters
    ----------
    path : str or Path
        Destination ``.pt`` file (parent dirs are created).
    model : torch.nn.Module
        The model whose ``state_dict`` is saved. Must expose a fully-qualified class
        importable as ``f"{type(model).__module__}.{type(model).__name__}"`` and,
        unless ``config`` is given, a ``config_dict()`` returning its rebuild kwargs.
    meta : dict or None
        Free-form metadata stored verbatim (objective, provenance, recipe, ...).
    config : dict or None
        Rebuild kwargs for ``cls.from_config(**config)``. Defaults to
        ``model.config_dict()`` when the model provides it.
    """
    if config is None:
        if not hasattr(model, "config_dict"):
            raise TypeError(
                "save_checkpoint needs an explicit `config` when the model has no "
                "config_dict() method"
            )
        config = model.config_dict()
    cls = type(model)
    payload = {
        "state_dict": model.state_dict(),
        "model_class": f"{cls.__module__}.{cls.__name__}",
        "config": dict(config),
        "meta": dict(meta or {}),
        "loris_version": loris_core.__version__,
    }
    atomic_torch_save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """Load the raw checkpoint payload dict (no model construction)."""
    return torch.load(Path(path), map_location=map_location, weights_only=False)


def resolve_model_class(model_class: str) -> type:
    """Import the class a checkpoint's ``model_class`` names, always from this package.

    Only the package part is replaced: ``<package>.models.<module>.<Class>`` is imported as
    ``loris_core.models.<module>.<Class>``, so checkpoints written before the package was renamed
    load with this repository's code and nothing outside it is ever imported.
    """
    _, rest = model_class.split(".", 1)
    if not rest.startswith("models."):
        raise ValueError(f"unexpected model_class {model_class!r} (expected <package>.models.<module>.<Class>)")
    module_name, cls_name = f"loris_core.{rest}".rsplit(".", 1)
    return getattr(importlib.import_module(module_name), cls_name)


def load_model(path: str | Path, map_location: str = "cpu") -> torch.nn.Module:
    """Reconstruct a model from a checkpoint (architecture-agnostic), in eval mode.

    Imports ``model_class`` (:func:`resolve_model_class`), rebuilds via ``cls.from_config(**config)``, loads the
    weights (strict), and returns the model on ``map_location`` in ``eval`` mode.
    """
    ckpt = load_checkpoint(path, map_location=map_location)
    cls = resolve_model_class(ckpt["model_class"])
    model = cls.from_config(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(map_location).eval()
