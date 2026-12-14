#!/usr/bin/env python3
r"""Score a variant table with a frozen csp001 SpliceAI-series model (ΔPSI).

Thin CLI over :func:`model.score_variants`. Given a variant table carrying signed
junction-distance columns (``dist_to_donor`` / ``dist_to_acceptor``), it computes the
SpliceAI-style ref-vs-alt delta at each exon's annotated donor + acceptor::

    score = donor_delta + acceptor_delta   (inclusion-oriented: + = more inclusion)

The ``--handle`` accepts any manifest handle, including an ensemble
``<family>.<arm>.ens`` (the primary "usable model": mean over that family+arm's
members) -- e.g. ``spliceai.lncrna.ens``. Generalizes the csp001 MPRA scorer
``analysis/spliceai-pangolin_FT/pipeline/score_mpra_variants.py`` (same geometry) to
the frozen release, so it reproduces the recorded MPRA rows.

Run with the torch env::

    $HOME/opt/miniforge3/envs/torch/bin/python score_variants.py \
        --handle spliceai.lncrna.ens \
        --refined /path/opensplice.refined.GRCh38.tsv \
        --genome-h5 $HOME/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 \
        --key-col variant_id --pos-col position --snv-filter-col mut_type \
        --out-tsv preds/spliceai.lncrna.ens.tsv

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # skill root -> import model.*
from model import DEFAULT_WINDOW, Ensemble, load, score_variants  # noqa: E402

logger = logging.getLogger("score_variants")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--handle", required=True,
                   help="manifest handle or ensemble (e.g. spliceai.lncrna.ens, pangolin.mrna.r1t0)")
    p.add_argument("--refined", required=True, help="variant table (abs path)")
    p.add_argument("--out-tsv", required=True, help="output per-variant score TSV")
    p.add_argument("--genome-h5", required=True, help="integer-encoded GenomeH5 (build must match table)")
    p.add_argument("--key-col", default="variant_id", help="per-variant key column (read + output)")
    p.add_argument("--pos-col", default="position", help="1-based variant position column")
    p.add_argument("--snv-filter-col", default="mut_type",
                   help='keep rows where <col> == "sub"; pass "" for SNV-only tables (e.g. MFASS)')
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                   help="model output window W (L = 2*flank + W); default 5000")
    p.add_argument("--site-halfwidth", type=int, default=0,
                   help="exact site only: must be 0 (release copy; no ±N max-read)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="score only the first N SNVs (smoke test)")
    p.add_argument("--device", default="cuda", help="cuda|cpu")
    p.add_argument("--no-verify-sha256", action="store_true", help="skip weight checksum check")
    args = p.parse_args()
    if args.site_halfwidth != 0:  # release copy: exact-site readout only
        p.error("--site-halfwidth: only the exact-site readout (0) is released")
    return args


def main() -> None:
    """CLI entrypoint: load the handle, score every SNV, write one TSV."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    args = parse_args()
    t0 = time.time()
    logger.info("CLI: %s", " ".join(sys.argv))
    logger.info("cwd=%s handle=%s device=%s", os.getcwd(), args.handle, args.device)

    obj = load(args.handle, device=args.device, verify_sha256=not args.no_verify_sha256)
    models = obj.members if isinstance(obj, Ensemble) else [obj]
    logger.info("loaded %s (%d model%s)", args.handle, len(models), "" if len(models) == 1 else "s")

    need = [args.key_col, "chrom", args.pos_col, "ref", "alt", "strand",
            "dist_to_donor", "dist_to_acceptor"]
    if args.snv_filter_col:
        need.append(args.snv_filter_col)
    need = list(dict.fromkeys(need))
    table = pl.read_csv(args.refined, separator="\t", infer_schema_length=50_000, columns=need)
    if args.snv_filter_col:
        table = table.filter(pl.col(args.snv_filter_col) == "sub")
    if args.limit is not None:
        table = table.head(args.limit)
    logger.info("scoring %d SNV rows (refined=%s)", table.height, args.refined)

    res = score_variants(
        models, table.to_dicts(), args.genome_h5,
        key_col=args.key_col, pos_col=args.pos_col, window=args.window,
        site_halfwidth=args.site_halfwidth, batch_size=args.batch_size,
        num_workers=args.num_workers, device=args.device,
    )

    out = pl.DataFrame({
        args.key_col: res["keys"],
        "score": res["score"],
        "donor_delta": res["donor_delta"],
        "acceptor_delta": res["acceptor_delta"],
        "donor_ref": res["donor_ref"],
        "donor_alt": res["donor_alt"],
        "acceptor_ref": res["acceptor_ref"],
        "acceptor_alt": res["acceptor_alt"],
    })
    out_path = Path(os.path.expanduser(args.out_tsv))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(out_path, separator="\t")

    logger.info("wrote %s (%d rows, mean_score=%.5f) flank=%d window=%d ref_mismatch=%d "
                "donor_oow=%d acc_oow=%d (%.1fs)", out_path, out.height,
                float(res["score"].mean()), res["flank"], args.window,
                res["n_ref_mismatch"], res["n_donor_oow"], res["n_acc_oow"], time.time() - t0)


if __name__ == "__main__":
    main()
