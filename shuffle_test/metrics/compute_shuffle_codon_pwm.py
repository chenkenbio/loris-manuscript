#!/usr/bin/env python3
"""COMPUTE: codon-position base counts of the csh017 shuffled span for one block size k.

Sequence only (no model scores). For every kept exon of the ``--margin`` run (default 3:
``style.runs_for_margin`` = csh019, whose manifest and perms are symlinks to csh017's) the saved
stop-free chunk orders of block size ``--k`` (10 replicates; ``perms.tsv.gz``) are replayed
with the skill's ``block_shuffle`` (no new sampling) on the plain span ``[s, e)``
(``manifest.margin<margin>.plain.tsv``, exon-local, sense) with the ``rem = (e - s) % k``
leftover held in place, i.e. replicates 0-4 shuffle the sub-span ``[s, e - rem)`` and 5-9
``[s + rem, e)``. Each sub-span is asserted equal to the table's, each replayed exon to the one
csh017's scorer builds (``run_shuffle_test.load_perm_table`` + ``build_variants``, the model
call skipped), and each shuffled span is re-checked to hold no in-frame stop on the CDS grid
``grid0 = cds_region_start % 3``. Bases are counted over the whole span ``[s, e)`` (the held
leftover included) by codon position ``(i - grid0) % 3 + 1`` (``i`` = exon-local index; N
ignored). ``--k 0`` counts the reference (unshuffled) span once per exon, after checking that
it is stop-free too. ``--unconstrained`` instead draws the plain seeded shuffles
``run_shuffle_test.py`` makes without ``--perm-table`` (``derive_seed(0, exon_index, k, r)``,
may gain in-frame stops; no stop assert, the stop gain is logged) on the same sub-spans.

Writes ``<out-dir>/codon_pwm[.unconstrained].k<K>.tsv`` with columns ``k, codon_pos,
base (A/C/G/U), count`` (default out-dir ``data/compute.p3nt``); ``panel_shuffle_codon_pwm.py``
pools them into the per-k PWM. The m20 (csh015) branch was removed 2026-11-19 (backup
884351a).

Release copy (loris-manuscript ``shuffle_test/metrics``): defaults read the release ``data/``
(``exons/shuffle_mrna.manifest.tsv``, ``shuffle/perms.tsv.gz``; ``--data-dir``); the shuffle
core is ``loris`` (``block_shuffle``, ``derive_seed``, ``inframe_stops``: the skill's
``shuffle_sequence`` functions, verbatim), ``GenomeH5`` the vendored ``loris_core/`` at the repo
root, the scorer replay check ``shuffle_test/scripts/run_shuffle_test.py``; ``BASE_ORDER``
inlined from ``style``; default out-dir ``runs/shuffle_metrics/codon_pwm``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shuffle_data import (  # noqa: E402  (release copy: style names; puts the repo root on sys.path)
    OUT, ROOT, add_data_arg, add_margin_arg, manifest_path, runs_for_margin, set_data_dir,
)

BASE_ORDER: tuple[str, ...] = ("A", "C", "G", "U")  # style.BASE_ORDER (RNA alphabet)
SKILL_SCRIPTS = ROOT / "shuffle_test" / "scripts"  # the scorer copy (run_shuffle_test.py)
sys.path.insert(0, str(SKILL_SCRIPTS))  # run_shuffle_test (imported for the replay check)
from loris_core._io._genome import GenomeH5  # noqa: E402  (vendored loris_core/ at the repo root)
from loris import block_shuffle, derive_seed, inframe_stops  # noqa: E402  (= shuffle_sequence)

LOGGER = logging.getLogger("compute_shuffle_codon_pwm")
GENOME_H5 = "~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
N_REP = 10  # csh017 replicates per k
PERM_COLS = ["exon_id", "k", "replicate", "span_start", "span_end", "chunk_order",
             "inframe_stops", "cds_grid0"]
P3NT_COLS = ["exon_index", "anchor", "rem_fixed"]  # csh017 --anchor-split table extras


def p3nt_subspan(s: int, e: int, k: int, r: int) -> tuple[int, int]:
    """csh017's shuffled sub-span of the span ``[s, e)`` for block size ``k``, replicate ``r``.

    Parameters
    ----------
    s, e
        Half-open exon-local plain span (margin 3).
    k
        Block size.
    r
        Replicate (0-based).

    Returns
    -------
    tuple[int, int]
        ``[s, e - rem)`` for ``r < N_REP // 2`` (leftover held at the span end), else
        ``[s + rem, e)`` (held at the span start); ``rem = (e - s) % k``.
    """

    rem = (e - s) % k
    return (s + rem, e) if r >= N_REP // 2 else (s, e - rem)


def csh017_shuffles(table: dict, codes: np.ndarray, a: int, b: int, grid0: int,
                    exon_id: str, exon_index: int, k: int, margin: int) -> np.ndarray:
    """The shuffled exons csh017's scorer builds for one exon and block size (no model call).

    Replays ``run_shuffle_test.process_exon``'s ``--perm-table`` branch: a table span that
    differs from ``[a, b)`` must be a k-multiple sub-span of it and goes to
    ``build_variants(chunk_spans=)``, which shuffles it with the saved order and asserts the
    replay stop-free on the CDS grid. Run on the exon alone (window offset 0).

    Parameters
    ----------
    table
        ``run_shuffle_test.load_perm_table(perms)``: ``{(exon_id, k, r): (a, b, order, grid0)}``.
    codes
        Sense-oriented exon codes (N/A/C/G/T = 0-4).
    a, b
        Half-open exon-local plain span (the scorer's manifest span).
    grid0
        Exon-local codon-start residue.
    exon_id, exon_index
        Table key and seed index of the exon.
    k
        Block size.
    margin
        Protected junction margin of the run (nt).

    Returns
    -------
    np.ndarray
        ``(N_REP, len(codes))`` shuffled codes, replicate order.
    """

    import run_shuffle_test  # csh017 scorer (skill, read-only; imports torch)

    orders, spans = {}, {}
    for r in range(N_REP):
        ta, tb, order, tgrid = table[(exon_id, k, r)]
        assert tgrid == grid0, f"{exon_id} k={k} r={r}: table grid {tgrid} != {grid0}"
        if (ta, tb) != (a, b):
            assert a <= ta < tb <= b and (tb - ta) % k == 0, f"{exon_id} k={k} r={r}: [{ta}, {tb})"
            spans[(k, r)] = (ta, tb)
        orders[(k, r)] = order
    batch, _ = run_shuffle_test.build_variants(
        codes, a, b, codes.shape[0], 0, [k], N_REP, 0, exon_index, margin=margin,
        chunk_orders=orders, stop_grid=grid0, chunk_spans=spans)
    return batch[1:]  # row 0 = the original


def count_codon_bases(codes: np.ndarray, a: int, b: int, grid0: int) -> np.ndarray:
    """Count the bases of ``codes[a:b]`` by codon position.

    Parameters
    ----------
    codes
        Sense-oriented exon codes (N/A/C/G/T = 0-4).
    a, b
        Half-open exon-local span.
    grid0
        Exon-local codon-start residue (``cds_region_start % 3``).

    Returns
    -------
    np.ndarray
        ``(3, 4)`` counts, rows = codon position 1-3, columns = A/C/G/T (N dropped).
    """

    pos = (np.arange(a, b) - grid0) % 3
    return np.bincount(5 * pos + codes[a:b], minlength=15).reshape(3, 5)[:, 1:]


def main() -> None:
    """CLI entry point: one k -> its codon-position count table."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, required=True, choices=range(10),
                        help="block size 1-9; 0 = the reference (unshuffled) span")
    parser.add_argument("--unconstrained", action="store_true",
                        help="plain seeded shuffles (may gain in-frame stops) instead of the "
                             "saved stop-free orders; k 1-9 only")
    add_margin_arg(parser)
    add_data_arg(parser)
    parser.add_argument("--manifest", default=None,
                        help="plain-span manifest TSV (default: <data-dir>/exons/shuffle_mrna.manifest.tsv)")
    parser.add_argument("--perms", default=None,
                        help="stop-free chunk-order table (default: <data-dir>/shuffle/perms.tsv.gz)")
    parser.add_argument("--genome-h5", default=GENOME_H5, help="integer-encoded GenomeH5")
    parser.add_argument("--out-dir", default=str(OUT / "codon_pwm"),
                        help="output directory for codon_pwm.k<K>.tsv (default: "
                             "runs/shuffle_metrics/codon_pwm)")
    args = parser.parse_args()
    if args.unconstrained and args.k == 0:
        parser.error("--unconstrained needs a block size k = 1-9")
    runs_for_margin(args.margin)  # margin 3 only
    data = set_data_dir(args.data_dir)
    args.manifest = args.manifest or str(manifest_path("mrna", args.margin))
    args.perms = args.perms or str(data / "shuffle" / "perms.tsv.gz")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("manifest: %s; perms: %s", args.manifest, args.perms)

    kept = (pl.read_csv(os.path.expanduser(args.manifest), separator="\t")
            .filter(pl.col("status") == "kept")
            .with_row_index("exon_index"))  # run_shuffle_test.py seed index
    perms = pl.read_csv(os.path.expanduser(args.perms), separator="\t",
                        columns=PERM_COLS + P3NT_COLS, schema_overrides={"chunk_order": pl.Utf8})
    # the table spans are per-(k, r) sub-spans; [s, e) = the manifest's
    grids = perms.select("exon_id", "cds_grid0", seed_index="exon_index").unique()
    assert grids["exon_id"].n_unique() == grids.height == kept.height, \
        "grid / seed index differs within exon"
    exons = (kept.join(grids, on="exon_id", how="left", validate="1:1").sort("exon_index")
             .with_columns(span_start=pl.col("region_start"),
                           span_end=pl.col("region_start") + pl.col("region_len")))
    assert (exons["seed_index"] == exons["exon_index"]).all(), "csh017 seed index != row"
    assert (exons["cds_grid0"] == exons["cds_region_start"] % 3).all()
    orders = (perms.filter(pl.col("k") == args.k).sort("exon_id", "replicate")
              .group_by("exon_id", maintain_order=True).agg(pl.exclude("exon_id", "k")))
    orders = {o["exon_id"]: o for o in orders.iter_rows(named=True)}  # column -> per-r list
    if args.k > 0:
        assert len(orders) == kept.height, f"k={args.k}: {len(orders)} exons in perms"
    table = None  # stop-free: csh017's perm table as its scorer reads it
    if args.k > 0 and not args.unconstrained:
        import run_shuffle_test  # csh017 scorer (skill, read-only; imports torch)
        table = run_shuffle_test.load_perm_table(os.path.expanduser(args.perms))

    genome = GenomeH5(os.path.expanduser(args.genome_h5), onehot=False)
    counts = np.zeros((3, 4), dtype=np.int64)
    n_spans = 0  # spans counted
    span_stops = []  # --unconstrained: in-frame stops per shuffled span
    held = []  # leftover nt held in place per shuffled span
    n_csh017 = 0  # stop-free: shuffled exons equal to csh017's scorer's
    for ex in exons.iter_rows(named=True):
        codes = genome.fetch(ex["chrom"], int(ex["exon_start"]), int(ex["exon_end"]),
                             reverse=(ex["strand"] == "-"), onehot=False).astype(np.int64)
        a, b, grid0 = int(ex["span_start"]), int(ex["span_end"]), int(ex["cds_grid0"])
        if args.k > 0:  # shuffled sub-span per replicate
            o = orders[ex["exon_id"]]
            subs = [p3nt_subspan(a, b, args.k, r) for r in range(N_REP)]
            # = csh017's table sub-span (leftover at the end for r 0-4, start 5-9)
            assert o["replicate"] == list(range(N_REP)), ex["exon_id"]
            assert subs == list(zip(o["span_start"], o["span_end"])), \
                f"{ex['exon_id']} k={args.k}: sub-spans {subs} != csh017's"
            assert o["rem_fixed"] == [(b - a) % args.k] * N_REP, ex["exon_id"]
            assert o["anchor"] == ["left"] * (N_REP // 2) + ["right"] * (N_REP - N_REP // 2)
            held += [(b - a) - (hi - lo) for lo, hi in subs]
        if args.k == 0:
            n_stop = inframe_stops(codes, grid0, a, b)
            assert n_stop == 0, f"{ex['exon_id']} reference: {n_stop} in-frame stops"
            shuffled = [codes]
        elif args.unconstrained:
            shuffled = [block_shuffle(codes, lo, hi, args.k, np.random.default_rng(
                derive_seed(0, ex["exon_index"], args.k, r))) for r, (lo, hi) in enumerate(subs)]
            span_stops += [inframe_stops(shuf, grid0, a, b) for shuf in shuffled]
        else:
            chunk_orders, table_stops = o["chunk_order"], o["inframe_stops"]
            assert len(chunk_orders) == N_REP and not any(table_stops), ex["exon_id"]
            shuffled = []
            for r, (order, (lo, hi)) in enumerate(zip(chunk_orders, subs)):
                perm = [int(x) for x in order.split(",")]
                src = block_shuffle(np.arange(codes.shape[0]), lo, hi, args.k, None, perm=perm)
                shuf = codes[src]
                n_stop = inframe_stops(shuf, grid0, a, b)
                assert n_stop == 0, f"{ex['exon_id']} k={args.k} r={r}: {n_stop} in-frame stops"
                shuffled.append(shuf)
            if table is not None:  # the same exons from csh017's own scorer code
                ref = csh017_shuffles(table, codes, a, b, grid0, ex["exon_id"],
                                      ex["exon_index"], args.k, args.margin)
                assert np.array_equal(np.stack(shuffled), ref), \
                    f"{ex['exon_id']} k={args.k}: replay != csh017 scorer"
                n_csh017 += ref.shape[0]
        for seq in shuffled:
            counts += count_codon_bases(seq, a, b, grid0)
        n_spans += len(shuffled)

    out = pl.DataFrame({
        "k": [args.k] * 12,
        "codon_pos": [p for p in (1, 2, 3) for _ in BASE_ORDER],
        "base": list(BASE_ORDER) * 3,
        "count": counts.ravel().tolist(),
    })
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"codon_pwm{'.unconstrained' if args.unconstrained else ''}.k{args.k}.tsv"
    out.write_csv(path, separator="\t")
    if held:
        held = np.array(held)
        LOGGER.info("k=%d p3nt: %d / %d sub-spans == csh017's table span (anchor, rem_fixed "
                    "checked); leftover held in %d spans, mean %.2f, max %d nt%s", args.k,
                    len(held), n_spans, (held > 0).sum(), held.mean(), held.max(),
                    f"; {n_csh017} / {n_spans} shuffled exons == csh017 scorer (load_perm_table"
                    " + build_variants)" if table is not None else "")
    if args.unconstrained:  # the reference spans are stop-free (--k 0), so every stop is gained
        stops = np.array(span_stops)
        LOGGER.info("k=%d unconstrained: %d exons, %d spans, %d (%.1f%%) gained >= 1 in-frame "
                    "stop; stops per span mean %.2f, median %g, max %d; %s bases counted",
                    args.k, exons.height, n_spans, (stops > 0).sum(), 100 * (stops > 0).mean(),
                    stops.mean(), np.median(stops), stops.max(), f"{counts.sum():,}")
    else:
        LOGGER.info("k=%d: %d exons, %d spans, %d stop checks passed (0 in-frame stops), "
                    "%s bases counted", args.k, exons.height, n_spans, n_spans,
                    f"{counts.sum():,}")
    LOGGER.info("wrote %s (%d rows) in %.1fs", path, out.height, time.time() - t0)


if __name__ == "__main__":
    main()
