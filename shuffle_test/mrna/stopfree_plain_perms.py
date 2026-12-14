#!/usr/bin/env python3
r"""Sample stop-codon-free chunk orders on the plain exon span for one exon (csh015).

The csh015 sibling of the skill's ``stopfree_perms.py`` (csh013). The span is the
frame-free ``plain_region`` rule, ``[margin, margin + 3 * floor((L - 2 * margin) / 3))``,
read from the csh015 manifest (``region_start`` / ``region_len``), so it does **not** sit on
the codon grid: a multiple-of-3 ``k`` keeps each base's codon position, but its blocks
straddle codons. The stop constraint stays on the exon's **CDS** grid, ``grid0 =
cds_region_start % 3`` (the csh012 codon-aligned region start). For exon ``--exon-index i``
(row ``i`` of the manifest's kept exons, the scorer's ``exon_index``) and every ``(k,
replicate)`` this samples one order with :func:`shuffle_sequence.stopfree_chunk_order`
(RNG ``derive_seed(--seed, i, k, replicate)``, the csh012 / csh013 ``δ = 0`` seed) and
asserts the shuffled span has no in-frame stop. No ``δ = ±1`` rows (codon test retired).

Writes a TSV with one row per ``(k, replicate)``: the csh013 columns (``codon_offset = 0``)
plus ``cds_grid0`` (CDS codon-start residue, exon-local) and ``grid_offset = (s - cds_grid0)
% 3`` for the plain span start ``s`` (0 = the span happens to start on a codon). The scorer
replays it with ``run_shuffle_test.py --no-frame --perm-table`` (``cds_grid0`` sets its replay
stop check).

``--anchor-split`` (csh017 "p3nt", off by default): the ``rem = (e - s) % k`` leftover bases
stay in place instead of moving as a short block. Replicates ``r < n_shuffles // 2`` are
left-anchored and shuffle the sub-span ``[s, e - rem)`` (leftover fixed at the donor end), the
rest are right-anchored and shuffle ``[s + rem, e)`` (leftover fixed at the acceptor end), so
every moved block is exactly ``k`` nt. The order is sampled on the sub-span, the stop check
covers the full span ``[s, e)`` and every base outside the sub-span is asserted unchanged.
``span_start`` / ``span_end`` are then the sub-span, plus columns ``anchor`` (``left`` /
``right``) and ``rem_fixed``.

Env: base ``$HOME/opt/miniforge3/bin/python``; the repo root is put on ``sys.path`` (below), so
``import loris_core._io._genome`` resolves to the vendored ``loris_core/``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]                  # release repo root
sys.path.insert(0, str(REPO_ROOT))

from loris.shuffle import (  # noqa: E402  (skill, read-only)
    DEFAULT_BLOCK_SIZES,
    block_shuffle,
    derive_seed,
    inframe_stops,
    stopfree_chunk_order,
)

logger = logging.getLogger("stopfree_plain_perms")


def expand_path(path: str | os.PathLike[str]) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def exon_perm_rows(
    exon: dict,
    exon_index: int,
    codes: np.ndarray,
    block_sizes: list[int],
    n_shuffles: int,
    seed: int,
    anchor_split: bool = False,
) -> list[dict]:
    """Sample the stop-free orders of one exon's plain span; return its ``(k, replicate)`` rows.

    Parameters
    ----------
    exon : dict
        csh015 manifest row (``exon_id, chrom, strand, exon_start, exon_end, region_start,
        region_len, cds_region_start``).
    exon_index : int
        Index among the manifest's kept exons (seeding).
    codes : numpy.ndarray
        Sense-oriented int codes of the exon (no flank).
    block_sizes : list of int
        Block sizes ``k``.
    n_shuffles : int
        Replicates per ``k``.
    seed : int
        Run-level seed.
    anchor_split : bool, default False
        Keep the ``(e - s) % k`` leftover in place: replicates ``r < n_shuffles // 2`` shuffle
        ``[s, e - rem)``, the rest ``[s + rem, e)`` (module docstring).

    Returns
    -------
    list of dict
        One row per ``(k, replicate)``; columns as in the module docstring.
    """
    exon_start, exon_end = int(exon["exon_start"]), int(exon["exon_end"])
    s = int(exon["region_start"])
    e = s + int(exon["region_len"])
    grid0 = int(exon["cds_region_start"]) % 3
    off = [(grid0 + f) % 3 for f in (1, 2)]
    minus = exon["strand"] == "-"
    rows: list[dict] = []
    for k in block_sizes:
        rem = (e - s) % k if anchor_split else 0
        for r in range(n_shuffles):
            rseed = derive_seed(seed, exon_index, k, r)
            right = anchor_split and r >= n_shuffles // 2
            a, b = (s + rem, e) if right else (s, e - rem)      # shuffled sub-span
            order, diag = stopfree_chunk_order(codes, [(a, b)], k, grid0, np.random.default_rng(rseed))
            shuf = block_shuffle(codes, a, b, k, None, perm=order)
            n_stop = inframe_stops(shuf, grid0, s, e)           # full span, edge codons included
            assert n_stop == 0, f"{exon['exon_id']} k={k} r={r}: {n_stop} in-frame stops"
            assert np.array_equal(shuf[:a], codes[:a]) and np.array_equal(shuf[b:], codes[b:]), \
                f"{exon['exon_id']} k={k} r={r}: a base outside [{a}, {b}) moved"
            rows.append({
                "exon_id": exon["exon_id"], "exon_index": exon_index,
                "chrom": exon["chrom"], "strand": exon["strand"],
                "k": k, "codon_offset": 0, "replicate": r, "seed": rseed,
                "span_start": a, "span_end": b,
                "g_start": exon_end - b if minus else exon_start + a,
                "g_end": exon_end - a if minus else exon_start + b,
                "n_chunks": diag["n_chunks"], "chunk_order": ",".join(map(str, order.tolist())),
                "inframe_stops": n_stop,
                "offframe_stops_orig": sum(inframe_stops(codes, g, s, e) for g in off),
                "offframe_stops_shuf": sum(inframe_stops(shuf, g, s, e) for g in off),
                "n_proposals": diag["n_proposals"],
                "accept_rate": round(diag["accept_rate"], 5),
                "n_fixed": diag["n_fixed"],
                "cds_grid0": grid0, "grid_offset": (s - grid0) % 3,
                **({"anchor": "right" if right else "left", "rem_fixed": rem} if anchor_split else {}),
            })
    return rows


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=expand_path, required=True,
                   help="csh015 plain-span manifest TSV (with cds_region_start).")
    p.add_argument("--exon-index", type=int, required=True,
                   help="row index among the manifest's kept exons (the scorer's exon_index).")
    p.add_argument("--genome-h5", type=expand_path, required=True,
                   help="integer-encoded GenomeH5 (the scorer's --genome-h5).")
    p.add_argument("--block-sizes", type=int, nargs="+", default=list(DEFAULT_BLOCK_SIZES),
                   help="block sizes k (default 1..9).")
    p.add_argument("--n-shuffles", type=int, default=10, help="replicates per k (default 10).")
    p.add_argument("--seed", type=int, default=0, help="run-level seed.")
    p.add_argument("--anchor-split", action="store_true",
                   help="keep the (span %% k) leftover in place: the first half of the replicates "
                        "shuffle [s, e - rem), the rest [s + rem, e) (csh017 p3nt).")
    p.add_argument("-o", "--out", type=expand_path, required=True, help="output TSV.")
    return p.parse_args()


def main() -> None:
    """CLI entry point: one exon -> its stop-free plain-span chunk-order table."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    logger.info("cmd: %s", " ".join(sys.argv))
    logger.info("cwd: %s", os.getcwd())
    from loris_core._io._genome import GenomeH5  # vendored loris_core (repo root on sys.path)

    kept = pl.read_csv(args.manifest, separator="\t").filter(pl.col("status") == "kept")
    exon = kept.row(args.exon_index, named=True)
    codes = GenomeH5(args.genome_h5, onehot=False).fetch(
        exon["chrom"], int(exon["exon_start"]), int(exon["exon_end"]),
        reverse=(exon["strand"] == "-"), onehot=False).astype(np.int64)
    rows = exon_perm_rows(exon, args.exon_index, codes, args.block_sizes, args.n_shuffles, args.seed,
                          anchor_split=args.anchor_split)

    out = pl.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(args.out, separator="\t")
    logger.info("%s (index %d, len %d, grid_offset %d): %d rows; accept_rate min %.3f mean %.3f; "
                "n_fixed max %d; wrote %s in %.1fs", exon["exon_id"], args.exon_index,
                codes.shape[0], rows[0]["grid_offset"], out.height, out["accept_rate"].min(),
                out["accept_rate"].mean(), out["n_fixed"].max(), args.out, time.time() - t0)


if __name__ == "__main__":
    main()
