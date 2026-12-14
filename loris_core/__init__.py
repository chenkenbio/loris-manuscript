"""loris_core — splice-site identification and variant splicing-effect scoring.

The top-level package is intentionally light: it only exposes ``__version__``.
Datasets (``loris_core.datasets``) and the HDF5 I/O helpers (``loris_core._io``) are
imported explicitly by callers so that ``import loris_core`` stays fast and does not
pull in torch / pandas / polars.
"""

__version__ = "0.0.1"
