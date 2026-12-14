#!/usr/bin/env python3
r"""Check that ``score_variants.py`` reproduces the stored predictions, on a sample of each table.

The release tables (``data/predictions/<benchmark>.tsv.gz``) hold the manuscript's exact-site
scores, made by the analysis scorers on other GPUs (fp16 autocast for SpliceAI / Pangolin /
SpliceBERT). Re-scoring every table is not needed to show that the unified scorer computes the
same thing: a stratified sample per table is scored and compared with the stored values.

Subcommands (one table / one arm per call; ``run_equivalence.sh`` loops):

* ``sample``: write the sample keys of one table (fixed seed). OpenSplice: 3,000 rows stratified
  by mut_type x strand x region, + every GNAO1_e2 row (re-annotated donor) + 200 deletions that
  remove a site; FAS: 1,500 rows stratified by class; Vex-seq: all 2,055 rows; MaPSy: 1,000 rows
  stratified by set x strand. Strata get equal shares, capped at their size.
* ``compare``: new scores of one arm (a ``score_variants.py`` output) vs the stored ``<arm>``
  column and, when present, ``<arm>.dP_donor`` / ``<arm>.dP_acceptor``. Equivalent =
  |Δscore| <= 2e-3 on >= 99 % of rows, max |Δscore| <= 1e-2, and Spearman(new, stored) >=
  0.9995 for each site's ΔP. Writes ``<out>.json`` (statistics, verdict) and
  ``<out>.flagged.tsv``: every row with |Δscore| > 1e-2, with what is needed to diagnose it
  (variant class, transcript-oriented distance of each site to the change, deleted site, site
  outside the variant-centred window of that model).

* ``report``: one row per benchmark x arm: the Fig. 2d metric (figure / new) and decision of
  ``scripts/release/collect_predictions.py`` (``data/predictions/fidelity.tsv``: copied /
  replaced / versioned) + the equivalence statistics (sample, or full re-score vs the stored
  table: ``runs/score_variants/<ds>/<arm>.vs_stored.json``, made before the rebuild that
  replaces the stored columns). Writes ``<out>.tsv`` and ``<out>.md``.

Usage::

    python variant_effect/check_equivalence.py sample --dataset opensplice \
        --table data/predictions/opensplice.tsv.gz --out runs/equivalence/opensplice/keys.txt
    python variant_effect/check_equivalence.py compare --dataset opensplice \
        --table data/predictions/opensplice.tsv.gz --arm spliceai.base \
        --new runs/equivalence/opensplice/spliceai.base.tsv.gz \
        --out runs/equivalence/opensplice/spliceai.base

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_variants as sv  # noqa: E402

LOGGER = logging.getLogger("check_equivalence")

#: per-table sample rule: n rows over the strata (None = every row)
SAMPLES = {
    "opensplice": {"n": 3000, "strata": ["mut_type", "strand", "region"]},
    "fas": {"n": 1500, "strata": ["class"]},
    "vexseq": {"n": None, "strata": []},
    "mapsy": {"n": 1000, "strata": ["set", "strand"]},
}
N_SITE_DELETING = 200
SEED = 0
#: equivalence thresholds
TOL_ROW, FRAC_ROW, TOL_MAX, MIN_RHO = 2e-3, 0.99, 1e-2, 0.9995
#: arm prefix -> (flank, output window) of the variant-centred geometry
GEOMETRY = {"spliceai": (5000, 5000), "pangolin": (5000, 5000), "alphagenome": (4096, 8192),
            "sptransformer": (4000, 1000), "splicebert": (0, 1024)}
#: tables whose SpliceBERT scores use the site-centred geometry (no out-of-window sites)
SPLICEBERT_SITE = {"opensplice", "mfass"}


def read_table(path: str, columns: list[str] | None = None) -> tuple[pl.DataFrame, str]:
    """Read a release table as text; return it and its key column (first column)."""
    key = pl.read_csv(path, separator="\t", n_rows=0).columns[0]
    cols = None if columns is None else list(dict.fromkeys([key, *columns]))
    return pl.read_csv(path, separator="\t", columns=cols, infer_schema_length=0), key


def allocate(sizes: dict[tuple, int], n: int) -> dict[tuple, int]:
    """Equal shares of ``n`` over the strata, each capped at its size, leftover redistributed."""
    take = {k: 0 for k in sizes}
    left = min(n, sum(sizes.values()))
    open_ = [k for k in sizes if sizes[k] > 0]
    while left > 0:
        share = max(left // len(open_), 1)
        for k in list(open_):
            add = min(share, sizes[k] - take[k], left)
            take[k] += add
            left -= add
            if take[k] == sizes[k]:
                open_.remove(k)
            if left == 0:
                break
    return take


def site_deleted(rows: pl.DataFrame) -> pl.Series:
    """True where the variant removes the acceptor or the donor base."""
    out = []
    for pos, ref, alt, acc, don in rows.select("pos", "ref", "alt", "acceptor_pos",
                                               "donor_pos").iter_rows():
        c = sv.normalize(int(pos), ref, alt)
        out.append(sv.alt_coord(int(acc) - 1, c) is None or sv.alt_coord(int(don) - 1, c) is None)
    return pl.Series(out)


def sample(dataset: str, table_path: str, out: Path) -> None:
    """Write the sample keys of one table."""
    rule = SAMPLES[dataset]
    table, key = read_table(table_path)
    if rule["n"] is None:
        keys = table[key]
    else:
        sizes = {g: len(d) for g, d in table.group_by(rule["strata"])}
        take = allocate(sizes, rule["n"])
        parts = [d.sample(n=take[g], seed=SEED) for g, d in table.group_by(rule["strata"],
                                                                             maintain_order=True)]
        picked = pl.concat(parts)
        LOGGER.info("strata %s: %s", rule["strata"], {"/".join(map(str, g)): t for g, t in take.items()})
        if dataset == "opensplice":
            gnao1 = table.filter(pl.col("exon_id") == "GNAO1_e2")
            dels = table.filter(pl.col("ref").str.len_chars() != pl.col("alt").str.len_chars())
            dels = dels.with_columns(pl.col("pos", "acceptor_pos", "donor_pos").cast(pl.Int64))
            dels = dels.filter(site_deleted(dels))
            LOGGER.info("+ %d GNAO1_e2 rows, + %d of %d site-deleting deletions", gnao1.height,
                        min(N_SITE_DELETING, dels.height), dels.height)
            picked = pl.concat([picked.select(key), gnao1.select(key),
                                dels.sample(n=min(N_SITE_DELETING, dels.height), seed=SEED).select(key)])
        keys = picked[key].unique(maintain_order=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(keys.to_list()) + "\n")
    LOGGER.info("wrote %s: %d keys of %d rows", out, keys.len(), table.height)


def diagnose(rows: pl.DataFrame, dataset: str, arm: str) -> pl.DataFrame:
    """Variant class, site distances, deleted sites and out-of-window sites of flagged rows."""
    prefix = arm.split(".")[0]
    flank, window = GEOMETRY[prefix]
    site_geometry = prefix == "splicebert" and dataset in SPLICEBERT_SITE
    recs = []
    for r in rows.iter_rows(named=True):
        c = sv.normalize(int(r["pos"]), r["ref"], r["alt"])
        sites = {"donor": int(r["donor_pos"]) - 1, "acceptor": int(r["acceptor_pos"]) - 1}
        sign = 1 if r["strand"] == "+" else -1
        rec = {"class": sv.variant_class(c)}
        for k, s in sites.items():
            rec[f"dist_{k}"] = sign * (c.p - s)                  # transcript-oriented change - site
            rec[f"{k}_deleted"] = sv.alt_coord(s, c) is None
        if site_geometry:
            rec["recentred"] = ""
        else:
            jobs = sv.plan_row(0, int(r["pos"]), r["strand"], sites, c, "variant", flank, window)
            rec["recentred"] = ",".join(k for j in jobs if j.recentred for k in j.reads)
        recs.append(rec)
    return pl.concat([rows, pl.DataFrame(recs)], how="horizontal")


def compare(dataset: str, table_path: str, arm: str, new_path: str, out: Path) -> dict:
    """Compare one arm's new scores with the stored columns; write the verdict + flagged rows."""
    header = pl.read_csv(table_path, separator="\t", n_rows=0).columns
    per_site = f"{arm}.dP_donor" in header
    stored_cols = [arm] + ([f"{arm}.dP_donor", f"{arm}.dP_acceptor"] if per_site else [])
    table, key = read_table(table_path, sv.INPUT_COLS + stored_cols)
    table = table.with_columns(pl.col(stored_cols).cast(pl.Float64))
    new = pl.read_csv(new_path, separator="\t", schema_overrides={key: pl.String})
    j = new.join(table, on=key, how="inner", validate="1:1")
    if j.height != new.height:
        raise ValueError(f"{new.height - j.height} keys of {new_path} not in {table_path}")
    d = (j["score"] - j[arm]).abs()
    res = {"dataset": dataset, "arm": arm, "n": j.height, "per_site": per_site,
           "frac_le_tol": float((d <= TOL_ROW).mean()), "max_abs": float(d.max()),
           "median_abs": float(d.median()), "p99_abs": float(d.quantile(0.99)),
           "n_gt_max": int((d > TOL_MAX).sum()),
           "rho_score": float(stats.spearmanr(j["score"], j[arm]).statistic)}
    ok = res["frac_le_tol"] >= FRAC_ROW and res["max_abs"] <= TOL_MAX
    if per_site:
        for k in ("donor", "acceptor"):
            new_k, old_k = j[f"dP_{k}"].to_numpy(), j[f"{arm}.dP_{k}"].to_numpy()
            res[f"rho_{k}"] = float(stats.spearmanr(new_k, old_k).statistic)
            res[f"max_abs_{k}"] = float(np.abs(new_k - old_k).max())
            ok &= res[f"rho_{k}"] >= MIN_RHO
    res["equivalent"] = bool(ok)
    flagged = j.filter(d > TOL_MAX).with_columns(pl.Series("abs_diff", d.filter(d > TOL_MAX)))
    keep = [key, "abs_diff", "score", arm, *(["dP_donor", f"{arm}.dP_donor", "dP_acceptor",
                                              f"{arm}.dP_acceptor"] if per_site else []),
            *sv.INPUT_COLS]
    flagged = diagnose(flagged.select(keep).sort("abs_diff", descending=True), dataset, arm)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name(out.name + ".json").write_text(json.dumps(res, indent=1) + "\n")
    flagged.write_csv(out.with_name(out.name + ".flagged.tsv"), separator="\t")
    LOGGER.info("%s %s: %s", dataset, arm, json.dumps(res))
    if flagged.height:
        LOGGER.info("rows with |Δscore| > %g:\n%s", TOL_MAX, flagged.head(20))
    return res


def report(fidelity: str, equivalence: Path, rescored: Path, out: Path) -> pl.DataFrame:
    """Merge the Fig. 2d decisions of the release build with the equivalence statistics."""
    fid = pl.read_csv(fidelity, separator="\t", infer_schema_length=0).filter(pl.col("check") == "fig2d")
    rows = []
    for r in fid.iter_rows(named=True):
        ds, arm = r["benchmark"], r["column"]
        full, sample_ = rescored / ds / f"{arm}.vs_stored.json", equivalence / ds / f"{arm}.json"
        path = full if full.exists() else sample_ if sample_.exists() else None
        eq = json.loads(path.read_text()) if path else {}
        before, after = float(r["metric_before"]), float(r["metric_after"])
        figure = float(r["figure"])
        rows.append({
            "dataset": ds, "arm": arm, "metric": r["metric"], "n_metric": int(r["n"]),
            "figure": figure, "new": after, "delta": after - figure, "action": r["action"],
            "shipped_before": before,
            "check": "" if path is None else ("full re-score" if path == full else "sample"),
            "n_check": eq.get("n"), "frac_le_2e-3": eq.get("frac_le_tol"), "max_abs": eq.get("max_abs"),
            "rho_donor": eq.get("rho_donor"), "rho_acceptor": eq.get("rho_acceptor"),
            "n_gt_1e-2": eq.get("n_gt_max"), "equivalent": eq.get("equivalent")})
    rep = pl.DataFrame(rows, infer_schema_length=None)
    out.parent.mkdir(parents=True, exist_ok=True)
    rep.write_csv(out.with_name(out.name + ".tsv"), separator="\t")

    def fmt(v: object, spec: str) -> str:
        return "" if v is None else format(v, spec)

    lines = ["| dataset | arm | metric | figure | new | Δ | action | check (n) | ≤ 2e-3 | max \\|Δ\\| "
             "| ρ donor | ρ acceptor | equivalent |", "|" + " --- |" * 13]
    for r in rep.iter_rows(named=True):
        lines.append(f"| {r['dataset']} | {r['arm']} | {r['metric'].split(' ')[0]} | {r['figure']:.4f} | "
                     f"{r['new']:.4f} | {r['delta']:+.1e} | {r['action']} | {r['check']} ({fmt(r['n_check'], ',')}) | "
                     f"{fmt(r['frac_le_2e-3'], '.3f')} | {fmt(r['max_abs'], '.1e')} | {fmt(r['rho_donor'], '.5f')} | "
                     f"{fmt(r['rho_acceptor'], '.5f')} | {fmt(r['equivalent'], '')} |")
    out.with_name(out.name + ".md").write_text("\n".join(lines) + "\n")
    LOGGER.info("wrote %s.{tsv,md}: %d cells, actions %s, equivalent %s", out, rep.height,
                dict(rep["action"].value_counts().iter_rows()),
                dict(rep["equivalent"].value_counts().iter_rows()))
    return rep


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="write the sample keys of one table")
    s.add_argument("--dataset", required=True, choices=sorted(SAMPLES))
    s.add_argument("--table", required=True)
    s.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("compare", help="compare one arm's new scores with the stored ones")
    c.add_argument("--dataset", required=True)
    c.add_argument("--table", required=True)
    c.add_argument("--arm", required=True)
    c.add_argument("--new", required=True, help="score_variants.py output")
    c.add_argument("--out", required=True, type=Path, help="output prefix")
    r = sub.add_parser("report", help="one row per benchmark x arm: decision + equivalence")
    r.add_argument("--fidelity", default="data/predictions/fidelity.tsv")
    r.add_argument("--equivalence", type=Path, default=Path("runs/equivalence"))
    r.add_argument("--rescored", type=Path, default=Path("runs/score_variants"))
    r.add_argument("--out", type=Path, default=Path("runs/score_variants/report"))
    return p.parse_args()


def main() -> None:
    """Run one subcommand."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOGGER.info("CLI: %s", " ".join(sys.argv))
    t0 = time.time()
    if args.cmd == "sample":
        sample(args.dataset, args.table, args.out)
    elif args.cmd == "compare":
        compare(args.dataset, args.table, args.arm, args.new, args.out)
    else:
        report(args.fidelity, args.equivalence, args.rescored, args.out)
    LOGGER.info("done in %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
