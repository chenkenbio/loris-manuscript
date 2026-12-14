#!/usr/bin/env python3
r"""Build the canonical, length-uniform coding-exon cohort for the codon-shuffle probe (csh010).

Pool = internal, fully-CDS exons of **Ensembl-canonical** protein-coding transcripts in one
GENCODE GTF (primary contigs), from the skill's own ``parse_gtf`` + ``collect_candidates``.
The pool is binned by ``exon_len // bin_width`` over ``[min_len, max_len)``. Within each bin
the candidates are shuffled (``--seed``, per-bin stream) and phase-validated with the skill's
``fetch_phase`` + ``shuffleable_region``; an exon is **valid** only if it is ``kept`` at
**every** ``--margins`` value (so one exon set serves the whole protected-margin sweep). The
first ``--per-bin`` valid exons are taken, or all of them when the bin is sparse.

Outputs (``--out-dir``):

* ``manifest.master.tsv`` -- the sampled exons in the skill's ``MANIFEST_COLUMNS`` format
  (region geometry at the strictest margin; per-margin manifests are derived from it by
  ``margin-sweep/scripts/make_margin_manifests.py``).
* ``bins.tsv`` -- per bin: ``n_candidates`` / ``n_valid`` / ``n_sampled``.
* ``provenance.txt`` -- command, seed, inputs (+ md5) and the master md5.

The skill is imported read-only (never edited). Env: base ``$HOME/opt/miniforge3/bin/python``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

SKILL_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"   # release: shuffle_test/scripts
sys.path.insert(0, str(SKILL_SCRIPTS))
sys.path.insert(0, str(SKILL_SCRIPTS.parents[1]))                  # release repo root (loris)
from _phase import fetch_phase  # noqa: E402
from build_exon_set import collect_candidates, parse_gtf, write_manifest  # noqa: E402
from loris.shuffle import shuffleable_region  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)


def expand_path(path: str | os.PathLike[str]) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def md5sum(path: str | os.PathLike[str], chunk: int = 1 << 24) -> str:
    """Return the hex md5 of a file (streamed)."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def validate(row: dict, orf: h5py.File, margins: list[int], min_codons: int) -> dict:
    """Phase-validate one exon at every margin; geometry is kept from the strictest one.

    Parameters
    ----------
    row : dict
        Candidate exon row from ``collect_candidates``.
    orf : h5py.File
        Open ORF codon-phase track (same GENCODE release as the GTF).
    margins : list of int
        Protected margins; the exon is ``kept`` only if kept at all of them.
    min_codons : int
        Minimum shuffleable codons (``shuffleable_region(min_shuffle_codons=...)``).

    Returns
    -------
    dict
        ``row`` plus the five region columns (at ``max(margins)``); ``status`` is
        ``kept`` or the first reject reason as ``<reason>@m<margin>``.
    """
    track = fetch_phase(orf, row["chrom"], row["exon_start"], row["exon_end"], row["strand"])
    status = "kept"
    for m in sorted(margins):
        reg = shuffleable_region(track.phase, margin=m, min_shuffle_codons=min_codons)
        if reg.status != "kept":
            status = f"{reg.status}@m{m}"
            break
    reg = shuffleable_region(track.phase, margin=max(margins), min_shuffle_codons=min_codons)
    return {**row, "first_codon_start": reg.first_codon_start, "region_start": reg.region_start,
            "region_len": reg.region_len, "n_shuffle_codons": reg.n_shuffle_codons,
            "status": status}


def sample_bins(
    candidates: list[dict],
    orf: h5py.File,
    margins: list[int],
    min_codons: int,
    min_len: int,
    max_len: int,
    bin_width: int,
    per_bin: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Length-bin the pool and take the first ``per_bin`` valid exons of each shuffled bin.

    Returns
    -------
    tuple of list of dict
        ``(sampled, bins)``: the sampled manifest rows (bin order, then shuffled order) and
        one summary row per bin.
    """
    by_bin: dict[int, list[dict]] = {}
    for row in candidates:
        if min_len <= row["exon_len"] < max_len:
            by_bin.setdefault(row["exon_len"] // bin_width, []).append(row)

    sampled: list[dict] = []
    bins: list[dict] = []
    reasons: Counter[str] = Counter()
    for b in range(min_len // bin_width, -(-max_len // bin_width)):
        pool = sorted(by_bin.get(b, []), key=lambda r: (r["chrom"], r["exon_start"],
                                                        r["exon_end"], r["strand"]))
        order = np.random.default_rng([seed, b]).permutation(len(pool))
        valid = []
        for i in order:
            row = validate(pool[i], orf, margins, min_codons)
            reasons[row["status"]] += 1
            if row["status"] == "kept":
                valid.append(row)
        take = valid[:per_bin]
        sampled.extend(take)
        bins.append({"bin": b, "len_lo": b * bin_width, "len_hi": (b + 1) * bin_width,
                     "n_candidates": len(pool), "n_valid": len(valid), "n_sampled": len(take)})
        logger.info("bin [%d, %d): %d candidates, %d valid, %d sampled",
                    b * bin_width, (b + 1) * bin_width, len(pool), len(valid), len(take))
    logger.info("status breakdown over the pool: %s", dict(reasons))
    return sampled, bins


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    home = os.path.expanduser("~")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gtf", type=expand_path,
                   default=f"{home}/db/gencode/GRCh37/v50lift37/gencode.v50lift37.annotation.gtf",
                   help="GENCODE GTF (optionally gzipped).")
    p.add_argument("--orf-h5", type=expand_path,
                   default=f"{home}/Documents/cisplice/cisplice-data/data/ORF/"
                           "gencode.v50lift37.ORF.GRCh37.h5",
                   help="ORF codon-phase HDF5 of the same GENCODE release.")
    p.add_argument("--out-dir", type=expand_path, default="manifests",
                   help="output directory (manifest.master.tsv, bins.tsv, provenance.txt).")
    p.add_argument("--margins", type=int, nargs="+", default=[3, 5, 10, 20, 30],
                   help="protected margins an exon must be valid at (default 3 5 10 20 30).")
    p.add_argument("--min-shuffle-codons", type=int, default=10,
                   help="minimum shuffleable codons (default 10).")
    p.add_argument("--min-len", type=int, default=100, help="smallest exon length (default 100).")
    p.add_argument("--max-len", type=int, default=5000,
                   help="exon length upper bound, exclusive (default 5000).")
    p.add_argument("--bin-width", type=int, default=100, help="length-bin width (default 100).")
    p.add_argument("--per-bin", type=int, default=20, help="exons per bin (default 20).")
    p.add_argument("--seed", type=int, default=0, help="seed for the per-bin shuffles.")
    return p.parse_args()


def main() -> None:
    """CLI entry point: GTF + ORF track -> length-uniform master manifest."""
    args = parse_args()
    t0 = time.time()
    cmd = " ".join(sys.argv)
    logger.info("cmd: %s", cmd)
    logger.info("cwd: %s", os.getcwd())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tx_exons, tx_cds, tx_meta = parse_gtf(args.gtf, {"protein_coding"}, require_basic=False,
                                          canonical_only=True, primary_only=True)
    candidates = collect_candidates(tx_exons, tx_cds, tx_meta)
    with h5py.File(args.orf_h5, "r") as orf:
        sampled, bins = sample_bins(candidates, orf, args.margins, args.min_shuffle_codons,
                                    args.min_len, args.max_len, args.bin_width, args.per_bin,
                                    args.seed)

    master = out_dir / "manifest.master.tsv"
    write_manifest(sampled, str(master))
    with open(out_dir / "bins.tsv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(bins[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(bins)

    lines = [
        f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"host: {os.uname().nodename}",
        f"cwd: {os.getcwd()}",
        f"cmd: {cmd}",
        f"seed: {args.seed}",
        f"filters: Ensembl_canonical, gene_type=protein_coding, primary contigs, internal, "
        f"fully CDS; kept at margins {args.margins} with >= {args.min_shuffle_codons} codons",
        f"bins: [{args.min_len}, {args.max_len}) by {args.bin_width} nt, <= {args.per_bin} per bin",
        f"gtf: {args.gtf}  md5={md5sum(args.gtf)}",
        f"orf_h5: {args.orf_h5}  md5={md5sum(args.orf_h5)}",
        f"skill: {SKILL_SCRIPTS}",
        f"n_candidates_in_range: {sum(b['n_candidates'] for b in bins)}",
        f"n_sampled: {len(sampled)}",
        f"manifest.master.tsv md5={md5sum(master)}",
    ]
    (out_dir / "provenance.txt").write_text("\n".join(lines) + "\n")
    logger.info("provenance:\n%s", "\n".join(lines))
    logger.info("done in %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
