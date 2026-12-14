#!/usr/bin/env python3
"""COMPUTE: null ranks of LCL427 case variants against the model's own unchanged variant-site pairs.

Release copy of ``fig2_lcl_variants/case_checks.py`` reduced to its rank code (``logit_ranks``; ``site_score`` and
``logit`` copied from ``audit_logit/audit_logit_pr.py``). The periodicity block, the genome / ``case.json`` /
``transcripts.tsv`` reads and checks of the source are dropped (case folders built from non-public RNA-seq
intermediates), and so are the ranks against the wider null sets of the source (all testable rare-headline nulls of
the site type, and their ascertainable subset with co-carried neighbours): the release table only holds the task
rows, so the null set is the source's ``ascu`` set = the task's null rows of the case's site type.

Per case (``--cases``: ``<gene>.<chrom>-<pos>-<ref>-<alt>.<site_type>_<direction>``, default the four Extended Data
cases) and model (SpliceAI-LORIS ``loris``, SpliceAI ``spliceai``), from ``data/lcl/lcl427_benchmark.tsv.gz``:

* ``<m>_ref``, ``<m>_alt``: site probability (REF / ALT), ``<m>_rel_pct`` = 100 (ALT - REF) / REF;
* ``<m>_rank_prob_ascu_pct``: null rank "top x%" = % of the null pairs (``in_<direction>_task``, ``label`` null,
  same site type; ``n_null_ascu``) whose direction-signed ΔP = ALT - REF is >= the case's (losses rank -ΔP);
* ``<m>_dlogit``, ``<m>_rank_logit_ascu_pct``: the same on the logit scale, logit(clip ALT) - logit(clip REF),
  clip [eps, 1 - eps] (``--eps``; Methods: 1e-3 and 1e-4);
* ``<m>_neglog10_rank``: -log10(max(rank_prob / 100, 1 / n_null_ascu)), the bar length of the rank panels.

Writes ``--out`` (TSV) + a log beside it.

Usage::

    python lcl/null_ranks.py --eps 1e-4 --out runs/lcl/null_ranks/ranks.eps1e-4.tsv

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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compute_pr import MODELS, PREFIX, SIGN, expand  # noqa: E402
from metrics import null_percentile  # noqa: E402

LOGGER = logging.getLogger("null_ranks")
REPO = HERE.parent
CASE_MODELS = {"loris": "loris", "base": "spliceai"}  # internal key -> output column prefix
#: the four example cases of the rank panels
CASES = ["MX1.chr21-41449295-G-A.donor_loss", "GMPR2.chr14-24236143-A-G.donor_loss",
         "TRAPPC6A.chr19-45165188-T-C.acceptor_loss", "CDK10.chr16-89691436-T-A.acceptor_loss"]


# --------------------------------------------------------------------------- #
# copied from audit_logit/audit_logit_pr.py
# --------------------------------------------------------------------------- #
def logit(p: np.ndarray) -> np.ndarray:
    """Log-odds of probabilities already clipped to (0, 1)."""

    return np.log(p) - np.log1p(-p)


def site_score(x: pl.DataFrame, prefix: str, score: str, eps: float) -> np.ndarray:
    """Per-row change at the site (ALT vs REF) on the requested scale.

    Parameters
    ----------
    x : pl.DataFrame
        Site rows with ``<prefix>_{ref,alt,delta}``.
    prefix : str
        Dataset column prefix of the model.
    score : str
        ``prob`` (ALT - REF) or ``logit`` (logit ALT - logit REF after clipping).
    eps : float
        Clip bound of the logit, [eps, 1 - eps].

    Returns
    -------
    np.ndarray
        float64 change per row (higher = more gain).
    """

    if score == "prob":
        return x[f"{prefix}_delta"].to_numpy().astype(np.float64)
    ref = np.clip(x[f"{prefix}_ref"].to_numpy().astype(np.float64), eps, 1 - eps)
    alt = np.clip(x[f"{prefix}_alt"].to_numpy().astype(np.float64), eps, 1 - eps)
    return logit(alt) - logit(ref)


# --------------------------------------------------------------------------- #
# from case_checks.py (logit_ranks: the ascu ranks only, no case.json checks)
# --------------------------------------------------------------------------- #
def logit_ranks(row: pl.DataFrame, nulls: pl.DataFrame, direction: str, eps: float,
                models: dict[str, str] | None = None) -> dict:
    """REF / ALT / relative / logit change and the two null ranks per model.

    Parameters
    ----------
    row : pl.DataFrame
        The case's table row (one row, ``<prefix>_{ref,alt,delta}`` of every model in ``models``).
    nulls : pl.DataFrame
        The task's null rows of the case's site type (= the source's ascertainable nulls without co-carried
        neighbours, ``ascu``).
    direction : str
        ``gain`` or ``loss`` (sign of the ranks).
    eps : float
        Logit clip bound [eps, 1 - eps].
    models : dict, optional
        {internal model key: output column prefix}; default ``CASE_MODELS`` (LORIS, SpliceAI).

    Returns
    -------
    dict
        Per model ``ref``, ``alt``, ``rel_pct``, ``dlogit``; then ``n_null_ascu`` + per model
        ``rank_prob_ascu_pct``, ``rank_logit_ascu_pct``.
    """

    out, new = {}, {}
    ascu = nulls
    sign = SIGN[direction]
    for m, col in (models or CASE_MODELS).items():
        p = PREFIX[m]
        ref, alt = float(row[f"{p}_ref"][0]), float(row[f"{p}_alt"][0])
        d_case = sign * row[f"{p}_delta"].cast(pl.Float64).to_numpy()
        q_prob_ascu = null_percentile(d_case, sign * ascu[f"{p}_delta"].cast(pl.Float64).drop_nans().to_numpy())[0]
        dl = site_score(row, p, "logit", eps)
        s = site_score(ascu, p, "logit", eps)
        q_logit_ascu = null_percentile(sign * dl, sign * s[np.isfinite(s)])[0]
        out |= {f"{col}_ref": ref, f"{col}_alt": alt, f"{col}_rel_pct": 100 * (alt - ref) / ref,
                f"{col}_dlogit": float(dl[0])}
        new |= {f"{col}_rank_prob_ascu_pct": 100 * q_prob_ascu, f"{col}_rank_logit_ascu_pct": 100 * q_logit_ascu}
    return out | {"n_null_ascu": ascu.height} | new


def main() -> None:
    """CLI entry point."""

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", default=CASES,
                    help="case ids <gene>.<chrom>-<pos>-<ref>-<alt>.<site_type>_<direction> (default: the 4 examples)")
    ap.add_argument("--dataset", default=str(REPO / "data" / "lcl" / "lcl427_benchmark.tsv.gz"))
    ap.add_argument("--eps", type=float, default=1e-4, help="logit clip bound [eps, 1 - eps]")
    ap.add_argument("--out", default=str(REPO / "runs" / "lcl" / "null_ranks" / "ranks.tsv"))
    args = ap.parse_args()
    out = expand(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(out.with_name(f"{out.stem}.{time.strftime('%Y%m%d_%H%M%S')}.log"))])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s | host: %s", os.getcwd(), os.uname().nodename)

    cols = [f"{PREFIX[m]}_{s}" for m in CASE_MODELS for s in ("ref", "alt", "delta")]
    x = pl.read_csv(expand(args.dataset), separator="\t", null_values=["NA"], columns=[
        "variant_id", "gene_name", "site_type", "label", "in_gain_task", "in_loss_task", *cols])
    LOGGER.info("%d task rows (%s); eps %g", x.height, args.dataset, args.eps)
    rows = []
    for case_id in args.cases:
        gene, var, case = case_id.split(".")
        site_type, direction = case.split("_")
        variant_id = var.replace("-", ":")
        row = x.filter((pl.col("variant_id") == variant_id) & (pl.col("gene_name") == gene)
                       & (pl.col("site_type") == site_type) & (pl.col("label") == direction))
        if row.height != 1:
            raise ValueError(f"{case_id}: {row.height} table rows")
        nulls = x.filter(pl.col(f"in_{direction}_task") & (pl.col("label") == "null")
                         & (pl.col("site_type") == site_type))
        lg = logit_ranks(row, nulls, direction, args.eps)
        for m, k in CASE_MODELS.items():
            lg[f"{k}_neglog10_rank"] = -np.log10(max(lg[f"{k}_rank_prob_ascu_pct"] / 100, 1 / lg["n_null_ascu"]))
        LOGGER.info("%s (n null %d, eps %g): %s", case_id, lg["n_null_ascu"], args.eps, " | ".join(
            f"{MODELS[m][0]} {lg[f'{k}_ref']:.3f} -> {lg[f'{k}_alt']:.3f} ({lg[f'{k}_rel_pct']:+.1f}%), top "
            f"{lg[f'{k}_rank_prob_ascu_pct']:.3g}% ΔP / {lg[f'{k}_rank_logit_ascu_pct']:.3g}% Δlogit "
            f"{lg[f'{k}_dlogit']:+.3f}" for m, k in CASE_MODELS.items()))
        rows.append({"case_id": case_id, "gene": gene, "variant_id": variant_id, "site_type": site_type,
                     "direction": direction, "eps": args.eps, **lg})
    tab = pl.DataFrame(rows, infer_schema_length=None)
    tab.write_csv(out, separator="\t")
    LOGGER.info("wrote %s (%d cases) in %.1f s", out, tab.height, time.time() - t0)


if __name__ == "__main__":
    main()
