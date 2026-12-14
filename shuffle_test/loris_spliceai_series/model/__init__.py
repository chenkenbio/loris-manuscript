r"""Frozen csp001 SpliceAI-series model package (self-contained release).

A static snapshot of the csp001 SpliceAI/Pangolin fine-tune stack:

* :mod:`model.spliceai` -- a **byte-for-byte** copy of
  ``loris_core/models/spliceai.py`` at freeze time (torch-only, no ``loris_core.*``
  imports). This is the frozen architecture.
* :mod:`model.loader` -- :func:`load_model` / :func:`load_ensemble` / :func:`load`,
  which rebuild that frozen class from each checkpoint's ``config`` and **ignore the
  stored ``model_class`` string** (the refactor-proofing move).
* :mod:`model.inference` -- :func:`predict_probs` (sequence -> per-base probs) and
  :func:`score_variants` (crop-aware ΔPSI). The variant path imports ``GenomeH5``
  **live** from :mod:`loris_core._io._genome` (stable data infra, deliberately not frozen).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from .inference import (
    ACCEPTOR,
    DEFAULT_WINDOW,
    DONOR,
    compute_geometry,
    encode_onehot,
    predict_probs,
    predict_probs_mean,
    score_variants,
)
from .loader import (
    CHANNEL_ORDER,
    Ensemble,
    ensemble_members,
    load,
    load_ensemble,
    load_manifest,
    load_model,
    sha256_of,
)
from .spliceai import SpliceAI, SpliceAIConfig, SpliceAIOutput

__all__ = [
    # architecture
    "SpliceAI", "SpliceAIConfig", "SpliceAIOutput",
    # loading
    "load", "load_model", "load_ensemble", "Ensemble", "ensemble_members",
    "load_manifest", "sha256_of", "CHANNEL_ORDER",
    # inference
    "predict_probs", "predict_probs_mean", "score_variants",
    "encode_onehot", "compute_geometry", "DONOR", "ACCEPTOR", "DEFAULT_WINDOW",
]
