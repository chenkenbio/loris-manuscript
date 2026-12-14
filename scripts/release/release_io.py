#!/usr/bin/env python3
r"""Shared I/O, fidelity checks and metrics of the release build (``collect_*.py``).

Fidelity rules (every step keeps them):

* sources are read-only; nothing is rescored by the build (re-scored cells are read as sources);
* tables are read with every column as String (:func:`read_tsv_str`), so copied values keep
  their exact source text;
* every written file is re-read and checked against what was written / its source
  (:func:`write_tsv_gz` + :func:`reread_equal`, :func:`copy_verbatim` = sha256);
* ``.tsv.gz`` is written with gzip ``mtime=0`` and no file name in the header, so rebuilds are
  byte-identical;
* tables are written to ``<name>.tmp`` and renamed (``os.replace``), so a concurrent reader never
  sees a partial file;
* no local absolute paths are written into generated tables (:func:`rel_source`).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import os
import shlex
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

LOGGER = logging.getLogger("release")
HOME = Path(os.path.expanduser("~"))
#: read-only sources (analysis repo, manuscript repo)
ANALYSIS = HOME / "Documents/cisplice/cisplice"
MANUSCRIPT = HOME / "Documents/cisplice/cisplice-manuscript"
LORIS_DATA_REPO = HOME / "Documents/cisplice/cisplice-data"
#: source roots and the label used for them in generated provenance tables
SOURCE_ROOTS = {
    "cisplice": ANALYSIS,
    "cisplice-manuscript": MANUSCRIPT,
    "cisplice-data": LORIS_DATA_REPO,
    "tsplice": Path("/data1/Documents/tsplice"),
    "models": Path("/data0/models"),
}


# ------------------------------------------------------------------ logging / CLI
def setup_logging(log_file: Path | None = None) -> None:
    """Log to stdout (and ``log_file``) with timestamps; log the command, cwd and host."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True,
                        format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    LOGGER.info("cmd: %s", shlex.join(sys.argv))
    LOGGER.info("cwd: %s | host: %s | python %s | polars %s", os.getcwd(), os.uname().nodename,
                sys.version.split()[0], pl.__version__)


def expand(path: str | Path) -> Path:
    """Expand ``~`` and environment variables."""
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def rel_source(path: Path) -> str:
    """``<repo>/<relative path>`` of a source file (no local absolute path in outputs)."""
    p = Path(path).resolve()
    for name, root in SOURCE_ROOTS.items():
        try:
            return f"{name}/{p.relative_to(root.resolve())}"
        except ValueError:
            continue
    raise ValueError(f"{path} is not under a known source root")


class Timer:
    """Context manager logging the wall time of a block."""

    def __init__(self, what: str) -> None:
        self.what = what

    def __enter__(self) -> "Timer":
        self.t0 = time.time()
        return self

    def __exit__(self, *exc: object) -> None:
        LOGGER.info("%s: %.1f s", self.what, time.time() - self.t0)


# ------------------------------------------------------------------ files
def sha256_of(path: Path) -> str:
    """Hex sha256 of a file (1 MiB blocks)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_verbatim(src: Path, dst: Path) -> str:
    """Copy ``src`` to ``dst`` and assert equal sha256; returns the sha256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    a, b = sha256_of(src), sha256_of(dst)
    assert a == b, f"copy differs: {src} -> {dst}"
    LOGGER.info("copied %s -> %s (%s bytes, sha256 %s)", rel_source(src), dst, f"{dst.stat().st_size:,}", a)
    return a


def read_tsv_str(path: Path, **kw: object) -> pl.DataFrame:
    """Read a (gzipped) TSV with every column as String (exact source text)."""
    return pl.read_csv(path, separator="\t", infer_schema=False, **kw)


def tmp_path(path: Path) -> Path:
    """``<path>.tmp``: written first, then renamed onto ``path`` (readers never see a partial file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + ".tmp")


def write_tsv_gz(df: pl.DataFrame, path: Path) -> None:
    """Write ``df`` as a gzipped TSV, gzip ``mtime=0`` and no file name (byte-reproducible); atomic."""
    tmp = tmp_path(path)
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0,
                                               compresslevel=6) as fh:
        df.write_csv(fh, separator="\t", null_value="")
    os.replace(tmp, path)
    LOGGER.info("wrote %s (%s rows x %d cols, %.1f MB)", path, f"{df.height:,}", df.width,
                path.stat().st_size / 1e6)


def write_tsv(df: pl.DataFrame, path: Path, include_header: bool = True) -> None:
    """Write a plain TSV (small tables, BED); atomic."""
    tmp = tmp_path(path)
    df.write_csv(tmp, separator="\t", include_header=include_header, null_value="")
    os.replace(tmp, path)
    LOGGER.info("wrote %s (%s rows x %d cols)", path, f"{df.height:,}", df.width)


def reread_equal(path: Path, expected: pl.DataFrame, has_header: bool = True) -> pl.DataFrame:
    """Re-read a written TSV as strings and assert it equals ``expected`` cast to String."""
    back = pl.read_csv(path, separator="\t", infer_schema=False, has_header=has_header)
    if not has_header:
        back.columns = expected.columns
    exp = expected.cast(pl.String)
    assert back.columns == exp.columns, f"{path}: columns {back.columns} != {exp.columns}"
    assert back.equals(exp), f"{path}: re-read differs from the frame written"
    LOGGER.info("check: %s re-reads equal to the frame written (%s rows)", path.name, f"{back.height:,}")
    return back


def assert_text_equal(a: pl.Series, b: pl.Series, what: str) -> None:
    """Assert two String series are equal element-wise (nulls equal)."""
    assert a.len() == b.len(), f"{what}: length {a.len()} != {b.len()}"
    assert a.equals(b), f"{what}: text differs ({int((a != b).sum())} rows)"


# ------------------------------------------------------------------ metrics
def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rho with average ranks (= ``scipy.stats.spearmanr``); NaN-free input."""
    from scipy.stats import spearmanr

    assert not (np.isnan(x).any() or np.isnan(y).any()), "NaN in Spearman input"
    return float(spearmanr(x, y).statistic)


def average_precision(score: np.ndarray, y: np.ndarray) -> float:
    """Average precision (= sklearn ``average_precision_score``; ties grouped by distinct score).

    Rows are sorted by score (descending, stable); precision / recall are evaluated at the end of
    every distinct-score group.
    """
    assert not np.isnan(score).any(), "NaN in AP scores"
    o = np.argsort(-score, kind="mergesort")
    s, t = score[o], y[o].astype(np.float64)
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    tp = np.cumsum(t)[last]
    fp = np.cumsum(1.0 - t)[last]
    prec = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0.0, tp / tp[-1]]) * prec))
