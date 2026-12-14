#!/usr/bin/env python3
"""COMPUTE: site-level PR curves, auPRC (paired variant bootstrap) and counts of the LCL427 rare-variant test.

Release copy: reads ``data/lcl/lcl427_benchmark.tsv.gz`` (the task rows of the rare headline, without the
``ambiguous`` rows; SpliceAI-LORIS ``loris_*`` and SpliceAI ``spliceai_*``; SpliceAI2 is not released), so only
``--rows ascertainable`` and ``--exclude ""`` apply; the number of bootstrap units (396,627 testable variant rows of
the scoring input, not a column of the table) is ``--n-var``. With two models there is one comparison per task:
``p_boot`` is reported and ``p_holm`` is empty (the manuscript's Holm correction was over LORIS vs SpliceAI and vs
SpliceAI2). The ``headline.tsv`` check runs only with ``--headline`` (analysis file, not released).
The text below is the source's.

Rows = ``collect_dataset.py``'s site table, rare headline (tier private / rare, <= 4 carriers; SNVs + indels)
without the ``ambiguous`` rows (default ``--exclude ambiguous``, see below).
Tasks (score = Δ at the row's site in its site-type channel; gains rank +Δ, losses -Δ; negatives = the testable
null rows, all null rows here):
- ``pooled``: gain rows of both site types vs every null row; loss rows vs the same nulls (main figure);
- ``split``: per site type (acceptor / donor) x direction, positives and nulls of that site type (supplement;
  = ``03_eval_phase2``'s headline tasks).
Metrics via ``pipeline/metrics.py`` (03's code): ``RankTask`` (AP with ties = sklearn average precision, the step
PR curve), ``paired_bootstrap`` (B = 2,000, seed 0, resampling the scored variant rows = ``rid``, n = the 396,627
testable variant rows, as 03) for each model's 95% CI and FRESP - each other model (diff, CI, two-sided p, Holm over
the 2 comparisons). Same resamples as 03, so the split rows reproduce ``headline.tsv``.
``--exclude`` (comma list of boolean dataset columns; default ``ambiguous`` = a co-carried rare neighbor near the
variant or site, the figure's rows) drops the rows flagged by any of them from positives and nulls alike before every
task (the bootstrap units stay the 396,627 variant rows). ``--exclude ""`` keeps every release label (the analysis
rows): only then is the ``headline.tsv`` check run.
``--rows`` (2026-11-20; default ``all`` = unchanged): ``ascertainable`` keeps, per task, the rows at sites meeting
SpliceAI's ascertainability criteria for its direction (gain tasks ``ascertainable_gain``, loss tasks
``ascertainable_loss``), positives and nulls alike (= ``audit_logit/audit_logit_pr.py --rows ascertainable``;
the manuscript's rows since 2026-11-20 (Extended Data Fig. 9a), ``data/compute_ascertainable/``). Same bootstrap units
and resamples.

Checks (log; any failure exits 1): with ``--exclude ""``, split auPRC, CIs, differences and Holm p = ``headline.tsv``
(rare_headline, all kinds; within its 4-decimal rounding); the drawn curve (points where recall increases)
integrates to the auPRC (<= 1e-4); every model ranks the same rows.

Outputs (``--out-dir``): ``pr_curves.tsv`` (layout, direction, site_type, model, recall, precision), ``auprc.tsv``,
``counts.tsv`` (positive / negative site rows, scored variant rows = (variant, gene strand) pairs, and distinct
variant ids), ``compute.<ts>.log``.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))  # release copy: metrics.py beside this file
from metrics import RankTask, paired_bootstrap  # noqa: E402

LOGGER = logging.getLogger("compute_pr")
# release copy: constants of fig2_lcl_variants/style.py (MODELS = {key: (label, colour)}, colour unused here;
# SpliceAI2 not released), DATA = the repository's data/, RUNS = its runs/
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
RUNS = REPO / "runs"
MODELS: dict[str, tuple[str, str]] = {"loris": ("SpliceAI-LORIS", "#F04B43"), "base": ("SpliceAI", "#B3B3B3")}
PREFIX: dict[str, str] = {"loris": "loris", "base": "spliceai"}
REF_MODEL = "loris"  # LORIS - each other model
N_VAR = 396627  # testable variant rows (in_p2) of the scoring input = bootstrap units


def expand(p: str | Path) -> Path:
    """Expand ``~`` and ``$VARS`` in a path."""

    return Path(os.path.expandvars(os.path.expanduser(str(p))))

# (layout, direction, site_type): "all" = both site types pooled
TASKS: list[tuple[str, str, str]] = (
    [("pooled", d, "all") for d in ("gain", "loss")]
    + [("split", d, st) for d in ("gain", "loss") for st in ("acceptor", "donor")]
)
SIGN = {"gain": 1.0, "loss": -1.0}


def task_rows(x: pl.DataFrame, direction: str, site_type: str) -> pl.DataFrame:
    """Positives (label = direction) and testable nulls of one task, with ``y``."""

    sel = (pl.col("label") == direction) | ((pl.col("label") == "null") & pl.col("testable"))
    if site_type != "all":
        sel &= pl.col("site_type") == site_type
    return x.filter(sel).with_columns(y=pl.col("label") == direction)


def step_curve(task: RankTask) -> tuple[np.ndarray, np.ndarray]:
    """PR curve at the score thresholds where recall increases (the AP integrand's points)."""

    tp, fp = task.curves()
    keep = np.diff(np.r_[0.0, tp]) > 0
    return tp[keep] / tp[-1], tp[keep] / (tp[keep] + fp[keep])


def check_headline(rows: list[dict], path: Path) -> tuple[float, bool]:
    """Max |diff| of the split rows vs ``headline.tsv`` (auPRC, CIs, FRESP - other, Holm p)."""

    hl = pl.read_csv(path, separator="\t").filter(
        (pl.col("metric") == "auprc") & (pl.col("group") == "rare_headline") & (pl.col("kind") == "all"))
    others = [m for m in MODELS if m != REF_MODEL]
    cols = ([m for m in MODELS] + [f"{m}_ci_{s}" for m in MODELS for s in ("lo", "hi")]
            + [f"{c}_{o}" for o in others for c in ("diff", "ci_lo", "ci_hi", "p_holm")])
    worst = 0.0
    for r in rows:
        layout, direction, site_type = r["key"]
        if layout != "split":
            continue
        h = hl.filter((pl.col("direction") == direction) & (pl.col("site_type") == site_type))
        if h.height != 1:
            raise ValueError(f"headline.tsv: {h.height} rows for {direction} {site_type}")
        d = max(abs(r[c] - h[c][0]) for c in cols)
        worst = max(worst, d)
        LOGGER.info("check split %s %s vs headline.tsv: %s | max |diff| %.1e", site_type, direction,
                    " ".join(f"{MODELS[m][0]} {r[m]:.4f}" for m in MODELS), d)
    return worst, worst <= 5e-5 + 1e-12


def main() -> None:
    """CLI entry point."""

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(DATA / "lcl" / "lcl427_benchmark.tsv.gz"))
    ap.add_argument("--n-var", type=int, default=N_VAR,
                    help="bootstrap units: testable variant rows of the scoring input (rid < n-var)")
    ap.add_argument("--headline", default=None, help="analysis headline.tsv (not released; default: no check)")
    ap.add_argument("--exclude", default="",
                    help='comma list of boolean dataset columns: drop flagged rows (release table: none left)')
    ap.add_argument("--rows", choices=["ascertainable"], default="ascertainable",
                    help="row set (ascertainable = ascertainable_<direction> sites per task; the release table "
                         "holds only these rows)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", default=str(RUNS / "lcl" / "compute_pr"))
    args = ap.parse_args()
    out = expand(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(sys.stdout), logging.FileHandler(out / f"compute.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s | host: %s", os.getcwd(), os.uname().nodename)

    score_cols = [f"{PREFIX[m]}_delta" for m in MODELS]
    exclude = [c for c in args.exclude.split(",") if c]
    asc = ["ascertainable_gain", "ascertainable_loss"] if args.rows == "ascertainable" else []
    x = pl.read_csv(expand(args.dataset), separator="\t", null_values=["NA"],
                    columns=["rid", "variant_id", "strand", "site_type", "label", "testable",
                             *score_cols, *exclude, *asc])  # release table: rare-headline rows only
    if asc and x.select(pl.col(asc).null_count()).sum_horizontal()[0]:
        raise ValueError(f"--rows ascertainable: NA in {asc} on rare-headline rows")
    if exclude:
        if x.select(pl.col(exclude).null_count()).sum_horizontal()[0]:
            raise ValueError(f"--exclude {exclude}: NA on rare-headline rows")
        flag = pl.any_horizontal(exclude)
        for r in x.group_by("label").agg(n=pl.len(), n_excl=flag.sum()).sort("label").iter_rows(named=True):
            LOGGER.info("exclude %s: %s %d of %d rows (%.2f%%)", "|".join(exclude), r["label"], r["n_excl"], r["n"],
                        100 * r["n_excl"] / r["n"])
        x = x.filter(~flag)
    n_var = args.n_var
    if x["rid"].max() >= n_var:
        raise ValueError(f"rid {x['rid'].max()} >= --n-var {n_var}")
    LOGGER.info("%d rare-headline site rows; rows %s; bootstrap over %d testable variant rows", x.height, args.rows,
                n_var)

    fns: dict[str, dict] = {m: {} for m in MODELS}
    counts, curves, fails = [], [], []
    for key in TASKS:
        layout, direction, site_type = key
        y = task_rows(x, direction, site_type)
        if asc:
            y = y.filter(pl.col(f"ascertainable_{direction}"))
        if y.select(pl.col(score_cols).is_nan().any()).row(0) != (False,) * len(score_cols):
            raise ValueError(f"{key}: NaN scores")
        pos, neg = y.filter(pl.col("y")), y.filter(~pl.col("y"))
        counts.append(dict(layout=layout, direction=direction, site_type=site_type,
                           n_pos_sites=pos.height, n_pos_variants=pos["rid"].n_unique(),
                           n_pos_variant_ids=pos["variant_id"].n_unique(), n_neg_sites=neg.height,
                           n_neg_variants=neg["rid"].n_unique(), n_neg_variant_ids=neg["variant_id"].n_unique(),
                           prevalence=pos.height / y.height))
        lab, rid = y["y"].to_numpy(), y["rid"].to_numpy()
        for m in MODELS:
            task = RankTask(SIGN[direction] * y[f"{PREFIX[m]}_delta"].to_numpy(), lab, rid)
            fns[m][key] = task.ap
            rec, prec = step_curve(task)
            integ = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
            ok = abs(integ - task.ap()) <= 1e-4 and task.n == y.height
            fails += [] if ok else [f"curve {key} {m}"]
            LOGGER.info("%s %s %s %s: n %d (%d pos), auPRC %.4f, curve %d points integrates to %.6f -> %s", layout,
                        site_type, direction, MODELS[m][0], task.n, task.n_pos, task.ap(), len(rec), integ,
                        "PASS" if ok else "FAIL")
            curves.append(pl.DataFrame({"layout": layout, "direction": direction, "site_type": site_type,
                                        "model": m, "recall": rec, "precision": prec}))
    counts = pl.DataFrame(counts)
    for r in counts.iter_rows(named=True):
        LOGGER.info("counts %s %s %s: positives %d sites (%d variant rows, %d variant ids), negatives %d (%d, %d), "
                    "prevalence %.4f", r["layout"], r["site_type"], r["direction"], r["n_pos_sites"],
                    r["n_pos_variants"], r["n_pos_variant_ids"], r["n_neg_sites"], r["n_neg_variants"],
                    r["n_neg_variant_ids"], r["prevalence"])

    rows = paired_bootstrap(fns, list(TASKS), n_var, args.n_boot, seed=0, ref=REF_MODEL)
    if exclude or args.headline is None:
        LOGGER.info("check split vs %s: skipped (--exclude %s)", args.headline, args.exclude)
    else:
        worst, ok = check_headline(rows, expand(args.headline))
        fails += [] if ok else ["headline"]
        LOGGER.info("check split vs %s: max |diff| %.1e -> %s", args.headline, worst, "PASS" if ok else "FAIL")
    tab = []
    for r in rows:
        layout, direction, site_type = r["key"]
        for m, (label, _) in MODELS.items():
            # release copy: with 2 models paired_bootstrap returns unsuffixed keys and no Holm p
            d = {} if m == REF_MODEL else {k: r.get(f"{k}_{m}", r.get(k)) for k in
                                           ("diff", "ci_lo", "ci_hi", "p_boot", "p_holm")}
            tab.append(dict(layout=layout, direction=direction, site_type=site_type, model=m, label=label,
                            auprc=r[m], ci_lo=r[f"{m}_ci_lo"], ci_hi=r[f"{m}_ci_hi"],
                            fresp_minus=d.get("diff"), diff_ci_lo=d.get("ci_lo"), diff_ci_hi=d.get("ci_hi"),
                            p_boot=d.get("p_boot"), p_holm=d.get("p_holm")))
    tab = pl.DataFrame(tab, infer_schema_length=None)
    for r in tab.iter_rows(named=True):
        LOGGER.info("auPRC %s %s %s %s: %.4f [%.4f, %.4f]%s", r["layout"], r["site_type"], r["direction"], r["label"],
                    r["auprc"], r["ci_lo"], r["ci_hi"], "" if r["fresp_minus"] is None else
                    f"; FRESP - {r['label']} {r['fresp_minus']:+.4f} [{r['diff_ci_lo']:+.4f}, {r['diff_ci_hi']:+.4f}]"
                    f" p {r['p_boot']:.4f}" + ("" if r["p_holm"] is None else f" (Holm {r['p_holm']:.4f})"))
    tab.write_csv(out / "auprc.tsv", separator="\t", float_precision=6)
    counts.write_csv(out / "counts.tsv", separator="\t", float_precision=6)
    pl.concat(curves).write_csv(out / "pr_curves.tsv", separator="\t", float_precision=6)
    LOGGER.info("wrote %s/{auprc,counts,pr_curves}.tsv in %.1f s", out, time.time() - t0)
    if fails:
        LOGGER.error("FAILED checks: %s", fails)
        sys.exit(1)
    LOGGER.info("all checks PASS")


if __name__ == "__main__":
    main()
