"""General-purpose utilities for loris_core (metrics, helpers).

Kept lightweight and dependency-minimal so ``import loris_core.utils`` stays cheap.
"""

from .metrics import approximate_ap, topk_accuracy

__all__ = ["approximate_ap", "topk_accuracy"]
