"""MPRA splicing-variant datasets (OpenSplice, MFASS, VexSeq, POU1F1 reporter).

``DATA_ROOT`` is where the vendored source tables live. It defaults to the
repo-root ``data/`` symlink (``-> ../cisplice-data/data``) and can be overridden
with the ``LORIS_CORE_DATA`` environment variable.

The dataset classes need ``torch`` (for ``torch.utils.data.Dataset``) and
``pandas``/``polars`` only when instantiated, not at import time.
"""

import os
from pathlib import Path

#: Root directory holding the vendored dataset tables (see module docstring).
DATA_ROOT = Path(
    os.environ.get("LORIS_CORE_DATA", Path(__file__).resolve().parents[2] / "data")
)

from .opensplice import OpenSpliceData
from .mfass import MfassData
from .vexseq import VexSeqData
from .pou1f1_reporter import GergicsPOU1F1Data

__all__ = [
    "DATA_ROOT",
    "OpenSpliceData",
    "MfassData",
    "VexSeqData",
    "GergicsPOU1F1Data",
]
