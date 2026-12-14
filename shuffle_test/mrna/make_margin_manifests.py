#!/usr/bin/env python3
r"""Derive per-margin exon manifests from one common master manifest (base env).

The margin sweep scores the **same** exon set at several protected-margin widths. But the
skill scorer (``run_shuffle_test.py``) re-derives each exon's shuffleable region from its
``--margin`` and *skips* any exon whose re-derived ``region_start``/``region_len`` disagree
with the manifest ("region drift" guard). So a single manifest cannot serve every margin --
each margin needs its own manifest carrying that margin's region geometry for the identical
exons.

This helper reads the ``status == "kept"`` rows of the master manifest (built once at the
strictest margin, so every exon keeps a >=``min_shuffle_codons``-codon body at *every*
swept margin) and, for each margin ``M``, recomputes
``shuffleable_region(phase, margin=M, min_shuffle_codons=...)`` per exon -- rewriting the
five margin-dependent columns (``first_codon_start``, ``region_start``, ``region_len``,
``n_shuffle_codons``, ``status``) and leaving everything else byte-identical. Output is one
``manifest.margin{M}.tsv`` per margin, in the exact skill manifest format (same columns,
same writer), so the scorer consumes it unchanged.

Reuses the skill's own helpers read-only (no skill edits): ``fetch_phase`` (``_phase.py``),
``shuffleable_region`` + ``MANIFEST_COLUMNS`` + ``write_manifest`` (``build_exon_set.py``).

Env: base ``$HOME/opt/miniforge3/bin/python`` (needs ``h5py`` + ``numpy``; no torch).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path

import h5py

# Read-only import of the frozen skill helpers (the skill is never modified).
SKILL_SCRIPTS = (
    Path(__file__).resolve().parents[1]
    / "scripts"                                                # release: shuffle_test/scripts
)
sys.path.insert(0, str(SKILL_SCRIPTS))
sys.path.insert(0, str(SKILL_SCRIPTS.parents[1]))              # release repo root (loris)
from _phase import fetch_phase  # noqa: E402
from build_exon_set import write_manifest  # noqa: E402  (uses MANIFEST_COLUMNS internally)
from loris.shuffle import shuffleable_region  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def expand_path(path: str | os.PathLike[str]) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def read_kept(master_tsv: str) -> list[dict]:
    """Read the ``status == "kept"`` rows of a skill exon manifest.

    Parameters
    ----------
    master_tsv : str
        Path to ``build_exon_set.py``'s master manifest TSV.

    Returns
    -------
    list of dict
        One dict per kept exon, keyed by :data:`MANIFEST_COLUMNS` (values as read, i.e.
        strings). Integer geometry columns are re-cast per margin downstream.
    """
    with open(master_tsv, newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t") if r["status"] == "kept"]
    logger.info("master %s: %d kept exons", master_tsv, len(rows))
    if not rows:
        raise SystemExit(f"no kept exons in {master_tsv}")
    return rows


def remargin_row(row: dict, orf: h5py.File, margin: int, min_shuffle_codons: int) -> dict:
    """Return a copy of ``row`` with region geometry recomputed at ``margin``.

    Fetches the exon's sense-oriented codon-phase track and recomputes the shuffleable
    region for the requested ``margin``, overwriting the five margin-dependent manifest
    columns. All other columns are carried through unchanged.

    Parameters
    ----------
    row : dict
        A kept master-manifest row (from :func:`read_kept`).
    orf : h5py.File
        Open ORF codon-phase HDF5.
    margin : int
        Protected exonic bp at each junction for this manifest.
    min_shuffle_codons : int
        Minimum shuffleable codons for a ``"kept"`` status (region geometry is
        margin-only; this flag only affects ``status``).

    Returns
    -------
    dict
        The re-margined row (same keys as :data:`MANIFEST_COLUMNS`).
    """
    out = dict(row)
    track = fetch_phase(
        orf, row["chrom"], int(row["exon_start"]), int(row["exon_end"]), row["strand"]
    )
    reg = shuffleable_region(track.phase, margin=margin, min_shuffle_codons=min_shuffle_codons)
    out.update(
        first_codon_start=reg.first_codon_start,
        region_start=reg.region_start,
        region_len=reg.region_len,
        n_shuffle_codons=reg.n_shuffle_codons,
        status=reg.status,
    )
    return out


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    home = os.path.expanduser("~")
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--master", type=expand_path, default="manifests/manifest.master.tsv",
                   help="master exon manifest (build_exon_set.py output; kept rows used).")
    p.add_argument("--orf-h5", type=expand_path,
                   default=f"{home}/Documents/cisplice/cisplice-data/data/ORF/gencode.v46.ORF.GRCh38.h5",
                   help="GENCODE ORF codon-phase HDF5 (same file build_exon_set.py used).")
    p.add_argument("--out-dir", type=expand_path, default="manifests",
                   help="directory for the per-margin manifest.margin{M}.tsv files.")
    p.add_argument("--margins", type=int, nargs="+", default=[3, 10, 20, 50],
                   help="protected margins (bp) to emit a manifest for (default 3 10 20 50).")
    p.add_argument("--min-shuffle-codons", type=int, default=10,
                   help="minimum shuffleable codons per exon (default 10 = 30 nt body).")
    return p.parse_args()


def main() -> None:
    """CLI entry point: master manifest -> one margin-correct manifest per margin."""
    args = parse_args()
    t0 = time.time()
    logger.info("cmd: %s", " ".join(sys.argv))
    logger.info("cwd: %s", os.getcwd())
    logger.info("master=%s margins=%s min_codons=%d", args.master, args.margins, args.min_shuffle_codons)

    kept = read_kept(args.master)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.orf_h5, "r") as orf:
        for margin in args.margins:
            rows = [remargin_row(r, orf, margin, args.min_shuffle_codons) for r in kept]
            n_kept = sum(1 for r in rows if r["status"] == "kept")
            out_path = out_dir / f"manifest.margin{margin}.tsv"
            write_manifest(rows, str(out_path))
            reg_lens = [int(r["region_len"]) for r in rows]
            logger.info("margin=%d: %d/%d kept; region_len min=%d max=%d",
                        margin, n_kept, len(rows), min(reg_lens), max(reg_lens))
            if n_kept != len(rows):
                logger.warning("margin=%d: %d exon(s) NOT kept -- common-set assumption violated!",
                               margin, len(rows) - n_kept)

    logger.info("done in %.2f s: wrote %d manifests to %s",
                time.time() - t0, len(args.margins), out_dir)


if __name__ == "__main__":
    main()
