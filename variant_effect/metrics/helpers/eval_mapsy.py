#!/usr/bin/env python3
r"""Evaluate exon-anchored model scores on the CAGI5 MaPSy benchmark (paired across models).

For every ``set`` (train / test) x ``assay`` (vivo / vitro) -- finite targets only --
and score column (``score`` = Δdonor + Δacceptor for both assays; ``acceptor_delta``
additionally for in vitro, whose 2-exon construct has no downstream exon, so only
the test exon's acceptor is used):

* pooled Pearson r (the literature headline) and pooled Spearman ρ;
* median per-exon Spearman ρ over exons with >= ``--min-exon-n`` variants;
* per set, loss-ESM auPRC (``esm_direction == "lower"``, ranked by -score; all rows,
  the ESM call is assay-independent), with prevalence.

95% CIs come from an **exon-clustered bootstrap** (``--n-boot`` resamples of exons with
replacement). The same resampled exons are used for every model, so the paired Δ vs
``--ref-model`` (with its CI and a two-sided bootstrap p) is a paired comparison.
``--member`` TSVs (e.g. SpliceAI m1..m5) get point estimates only, as replicates.

Outputs (in ``--out``): ``metrics.tsv``, ``paired_vs_<ref>.tsv``,
``metrics_members.tsv``, ``results.md``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from datetime import datetime

import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

logger = logging.getLogger("eval_mapsy")
ASSAYS = {"vivo": "log2_vivo_ratio", "vitro": "log2_vitro_ratio"}
SCORE_COLS = {"vivo": ["score"], "vitro": ["score", "acceptor_delta"]}


def pearson_cols(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Pearson r between ``y`` (n,) and every column of ``s`` (n, m)."""
    yc = y - y.mean()
    sc = s - s.mean(axis=0)
    den = np.sqrt((yc ** 2).sum() * (sc ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (yc @ sc) / den


def spearman_cols(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Spearman ρ (average-rank ties) between ``y`` and every column of ``s``."""
    return pearson_cols(rankdata(y), rankdata(s, axis=0))


def per_exon_rho(y: np.ndarray, s: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Per-exon Spearman ρ, shape (n_exons, m); NaN where an exon is degenerate."""
    return np.vstack([spearman_cols(y[g], s[g]) for g in groups])


def auprc_cols(label: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Average precision of a loss label ranked by -score, per column of ``s``."""
    if label.sum() == 0:
        return np.full(s.shape[1], np.nan)
    return np.array([average_precision_score(label, -s[:, j]) for j in range(s.shape[1])])


def load_preds(table: pl.DataFrame, preds: dict[str, str], cols: list[str]) -> pl.DataFrame:
    """Join every prediction TSV onto the table as ``<col>::<model>`` columns."""
    out = table
    for name, path in preds.items():
        p = pl.read_csv(os.path.expanduser(path), separator="\t", columns=["variant_key", *cols])
        p = p.rename({c: f"{c}::{name}" for c in cols})
        out = out.join(p, on="variant_key", how="left")
        n_miss = out[f"score::{name}"].null_count()
        assert n_miss == 0, f"{name}: {n_miss} table variants have no prediction"
    return out


def evaluate(df: pl.DataFrame, models: list[str], n_boot: int, seed: int,
             min_exon_n: int) -> tuple[list[dict], dict]:
    """Point metrics + exon-bootstrap replicates for every set x assay x score column.

    Returns
    -------
    tuple
        ``(records, boots)``: one record per (set, assay, score_col, metric, model) with
        the point estimate and descriptors; ``boots[(set, assay, score_col, metric)]`` is
        an ``(n_boot, n_models)`` array of bootstrap replicates (paired across models).
    """
    records, boots = [], {}
    rng = np.random.default_rng(seed)
    for st in ("train", "test"):
        sub = df.filter(pl.col("set") == st)
        exons = sub["exon_key"].unique().sort().to_list()
        # one shared resample of exons per replicate, reused by every assay / model
        draws = rng.integers(0, len(exons), size=(n_boot, len(exons)))
        tasks = [(a, c) for a in ASSAYS for c in SCORE_COLS[a]] + [("esm", "score"), ("esm", "acceptor_delta")]
        for assay, col in tasks:
            if assay == "esm":
                d = sub
            else:
                d = sub.filter(pl.col(ASSAYS[assay]).is_finite())
            s = d.select([f"{col}::{m}" for m in models]).to_numpy().astype(np.float64)
            ex_idx = {e: i for i, e in enumerate(exons)}
            codes = np.array([ex_idx[e] for e in d["exon_key"]])
            rows_by_exon = [np.flatnonzero(codes == i) for i in range(len(exons))]
            base = {"set": st, "assay": assay, "score_col": col, "n": d.height,
                    "n_exons_total": int(np.unique(codes).size)}
            if assay == "esm":
                lab = (d["esm_direction"] == "lower").to_numpy()
                point = {"auprc": auprc_cols(lab, s)}
                extra = {"auprc": {"prevalence": float(lab.mean()), "n_pos": int(lab.sum())}}
                bt = np.empty((n_boot, len(models)))
                for b in range(n_boot):
                    r = np.concatenate([rows_by_exon[i] for i in draws[b]])
                    bt[b] = auprc_cols(lab[r], s[r])
                boots[(st, assay, col, "auprc")] = bt
            else:
                y = d[ASSAYS[assay]].to_numpy().astype(np.float64)
                big = [i for i, g in enumerate(rows_by_exon) if g.size >= min_exon_n]
                rho_ex = (per_exon_rho(y, s, [rows_by_exon[i] for i in big])
                          if big else np.full((0, len(models)), np.nan))
                ex_pos = {e: k for k, e in enumerate(big)}           # exon -> row of rho_ex
                point = {"pearson": pearson_cols(y, s), "spearman": spearman_cols(y, s),
                         "per_exon_spearman": (np.nanmedian(rho_ex, axis=0) if big
                                               else np.full(len(models), np.nan))}
                extra = {"per_exon_spearman": {"n_exons": len(big)}}
                bp, bs, be = (np.empty((n_boot, len(models))) for _ in range(3))
                for b in range(n_boot):
                    r = np.concatenate([rows_by_exon[i] for i in draws[b]])
                    bp[b] = pearson_cols(y[r], s[r])
                    bs[b] = spearman_cols(y[r], s[r])
                    k = [ex_pos[i] for i in draws[b] if i in ex_pos]
                    be[b] = np.nanmedian(rho_ex[k], axis=0) if k else np.nan
                boots[(st, assay, col, "pearson")] = bp
                boots[(st, assay, col, "spearman")] = bs
                boots[(st, assay, col, "per_exon_spearman")] = be
            for metric, vals in point.items():
                bt = boots[(st, assay, col, metric)]
                lo, hi = np.nanpercentile(bt, [2.5, 97.5], axis=0)
                for j, m in enumerate(models):
                    records.append({**base, "metric": metric, "model": m, "value": float(vals[j]),
                                    "ci_lo": float(lo[j]), "ci_hi": float(hi[j]),
                                    **extra.get(metric, {})})
            logger.info("[%s/%s/%s] n=%d done", st, assay, col, d.height)
    return records, boots


def paired(records: list[dict], boots: dict, models: list[str], ref: str) -> list[dict]:
    """Paired Δ (model - ref) on the shared exon resamples, with CI and bootstrap p."""
    point = {(r["set"], r["assay"], r["score_col"], r["metric"], r["model"]): r["value"]
             for r in records}
    jr = models.index(ref)
    out = []
    for (st, assay, col, metric), bt in boots.items():
        for j, m in enumerate(models):
            if m == ref:
                continue
            d = bt[:, j] - bt[:, jr]
            d = d[np.isfinite(d)]
            if d.size == 0:
                continue
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = min(1.0, 2 * min((np.sum(d <= 0) + 1), (np.sum(d >= 0) + 1)) / (d.size + 1))
            out.append({"set": st, "assay": assay, "score_col": col, "metric": metric,
                        "model": m, "ref": ref,
                        "delta": point[(st, assay, col, metric, m)] - point[(st, assay, col, metric, ref)],
                        "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": float(p),
                        "n_boot": int(d.size)})
    return out


def member_metrics(df: pl.DataFrame, members: list[str], min_exon_n: int) -> list[dict]:
    """Point metrics (no bootstrap) for member TSVs, used as replicates."""
    recs = []
    for st in ("train", "test"):
        sub = df.filter(pl.col("set") == st)
        for assay, ycol in ASSAYS.items():
            d = sub.filter(pl.col(ycol).is_finite())
            y = d[ycol].to_numpy().astype(np.float64)
            groups = [np.asarray(g) for g in
                      d.with_row_index("i").group_by("exon_key", maintain_order=True).agg("i")["i"]]
            groups = [g for g in groups if g.size >= min_exon_n]
            for col in SCORE_COLS[assay]:
                s = d.select([f"{col}::{m}" for m in members]).to_numpy().astype(np.float64)
                vals = {"pearson": pearson_cols(y, s), "spearman": spearman_cols(y, s),
                        "per_exon_spearman": (np.nanmedian(per_exon_rho(y, s, groups), axis=0)
                                              if groups else np.full(len(members), np.nan))}
                for metric, v in vals.items():
                    for j, m in enumerate(members):
                        recs.append({"set": st, "assay": assay, "score_col": col, "metric": metric,
                                     "member": m, "family": re.sub(r"\.m\d+$", "", m),
                                     "value": float(v[j]), "n": d.height})
        lab = (sub["esm_direction"] == "lower").to_numpy()
        for col in ("score", "acceptor_delta"):
            s = sub.select([f"{col}::{m}" for m in members]).to_numpy().astype(np.float64)
            for j, v in enumerate(auprc_cols(lab, s)):
                recs.append({"set": st, "assay": "esm", "score_col": col, "metric": "auprc",
                             "member": members[j], "family": re.sub(r"\.m\d+$", "", members[j]),
                             "value": float(v), "n": sub.height})
    return recs


def fmt(v: float, lo: float, hi: float) -> str:
    """'0.512 [0.48, 0.54]' (or 'n/a')."""
    return "n/a" if not np.isfinite(v) else f"{v:.3f} [{lo:.2f}, {hi:.2f}]"


def write_markdown(path: str, met: pl.DataFrame, pair: pl.DataFrame, mem: pl.DataFrame,
                   ref: str, n_boot: int) -> None:
    """Human-readable summary tables."""
    cols = [("vivo", "score", "pearson", "vivo r"), ("vivo", "score", "spearman", "vivo ρ"),
            ("vivo", "score", "per_exon_spearman", "vivo per-exon ρ"),
            ("vitro", "score", "pearson", "vitro r"), ("vitro", "score", "spearman", "vitro ρ"),
            ("vitro", "score", "per_exon_spearman", "vitro per-exon ρ"),
            ("vitro", "acceptor_delta", "pearson", "vitro r (acc-only)"),
            ("esm", "score", "auprc", "loss-ESM auPRC")]
    lines = [f"# MaPSy benchmark results\n\nPoint estimate [95% CI, exon-clustered bootstrap, "
             f"{n_boot} reps]. Score = Δdonor + Δacceptor at the annotated exon sites "
             f"(inclusion-oriented); targets = log2(ALT/REF) spliced/input.\n"]
    for st in ("train", "test"):
        m = met.filter(pl.col("set") == st)
        lines.append(f"\n## {st}\n")
        n_info = []
        for a, c, k, _ in cols:
            r = m.filter((pl.col("assay") == a) & (pl.col("score_col") == c) & (pl.col("metric") == k))
            if r.height:
                r0 = r.row(0, named=True)
                tag = f"n={r0['n']}"
                if k == "per_exon_spearman":
                    tag += f", exons≥5: {r0['n_exons']}"
                if k == "auprc":
                    tag += f", pos={r0['n_pos']} (prev {r0['prevalence']:.3f})"
                n_info.append(f"{a}/{c}/{k}: {tag}")
        lines.append("| model | " + " | ".join(h for *_, h in cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for model in m["model"].unique(maintain_order=True):
            cells = []
            for a, c, k, _ in cols:
                r = m.filter((pl.col("model") == model) & (pl.col("assay") == a)
                             & (pl.col("score_col") == c) & (pl.col("metric") == k))
                cells.append(fmt(*r.select("value", "ci_lo", "ci_hi").row(0)) if r.height else "")
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines.append("\n" + "; ".join(n_info) + "\n")
        p = pair.filter(pl.col("set") == st)
        lines.append(f"\n### {st}: paired Δ vs `{ref}` (model − ref) [95% CI], bootstrap p\n")
        lines.append("| model | " + " | ".join(h for *_, h in cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for model in p["model"].unique(maintain_order=True):
            cells = []
            for a, c, k, _ in cols:
                r = p.filter((pl.col("model") == model) & (pl.col("assay") == a)
                             & (pl.col("score_col") == c) & (pl.col("metric") == k))
                if r.height:
                    d, lo, hi, pv = r.select("delta", "ci_lo", "ci_hi", "p_boot").row(0)
                    cells.append(f"{d:+.3f} [{lo:+.2f}, {hi:+.2f}] p={pv:.3g}")
                else:
                    cells.append("")
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
    if mem.height:
        fams = mem["family"].unique(maintain_order=True).to_list()
        two = len(fams) == 2
        lines.append("\n## Members (replicates; point estimates, mean ± sd over members)\n")
        if two:
            lines.append(f"Paired Δ = `{fams[0]}.m<i>` − `{fams[1]}.m<i>` (member i of the first "
                         "family was fine-tuned from member i of the second): mean [min, max], "
                         "k/n members with Δ > 0.\n")
        hdr = ["set", "assay", "score", "metric", *fams] + (["paired Δ (m_i)"] if two else [])
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("|---" * len(hdr) + "|")
        mem = mem.with_columns(pl.col("member").str.extract(r"\.(m\d+)$").alias("idx"))
        for (st, a, c, k), g in mem.group_by("set", "assay", "score_col", "metric",
                                             maintain_order=True):
            if g["value"].is_nan().all():
                continue
            cells = [str(x) for x in (st, a, c, k)]
            for f in fams:
                v = g.filter(pl.col("family") == f)["value"]
                cells.append(f"{v.mean():.3f} ± {v.std():.3f} (n={v.len()})")
            if two:
                w = (g.filter(pl.col("family") == fams[0]).select("idx", pl.col("value").alias("a"))
                      .join(g.filter(pl.col("family") == fams[1]).select("idx", pl.col("value").alias("b")),
                            on="idx"))
                d = (w["a"] - w["b"]).to_numpy()
                cells.append(f"{d.mean():+.3f} [{d.min():+.3f}, {d.max():+.3f}], "
                             f"{int((d > 0).sum())}/{d.size} > 0")
            lines.append("| " + " | ".join(cells) + " |")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    """CLI entrypoint."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", required=True, help="mapsy.hg19.tsv")
    p.add_argument("--pred", action="append", required=True, help="name=path (repeatable)")
    p.add_argument("--member", action="append", default=[],
                   help="name=path member TSV, e.g. spliceai.lncrna.m1=... (point metrics only)")
    p.add_argument("--ref-model", default="spliceai.lncrna.ens", help="paired-Δ reference model")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-exon-n", type=int, default=5, help="min variants per exon for per-exon ρ")
    p.add_argument("--max-site-dist", type=int, default=None,
                   help="drop rows (for all models) with |dist to either site| > N nt")
    p.add_argument("--out", required=True, help="output directory")
    args = p.parse_args()

    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(os.path.join(out, "eval.log"), mode="w")])
    t0 = time.time()
    logger.info("start %s cwd=%s", datetime.now().isoformat(timespec="seconds"), os.getcwd())
    logger.info("CLI: %s", " ".join(sys.argv))

    preds = dict(x.split("=", 1) for x in args.pred)
    members = dict(x.split("=", 1) for x in args.member)
    assert args.ref_model in preds, f"--ref-model {args.ref_model} not among --pred"
    table = pl.read_csv(os.path.expanduser(args.table), separator="\t", infer_schema_length=10_000)
    if args.max_site_dist is not None:
        # keep every model's site reads in-window (SpT's output window is variant +-500 nt)
        far = (pl.col("dist_to_acceptor").abs() > args.max_site_dist) | \
              (pl.col("dist_to_donor").abs() > args.max_site_dist)
        dropped = table.filter(far)
        for st, n in dropped.group_by("set").len().iter_rows():
            logger.info("--max-site-dist %d: dropped %d %s rows (a site beyond reach)",
                        args.max_site_dist, n, st)
        table = table.filter(~far)
    df = load_preds(table, {**preds, **members}, ["score", "acceptor_delta"])
    models = list(preds)

    records, boots = evaluate(df, models, args.n_boot, args.seed, args.min_exon_n)
    met = pl.DataFrame(records, infer_schema_length=None)
    pair = pl.DataFrame(paired(records, boots, models, args.ref_model), infer_schema_length=None)
    mem = (pl.DataFrame(member_metrics(df, list(members), args.min_exon_n), infer_schema_length=None)
           if members else pl.DataFrame())
    met.write_csv(os.path.join(out, "metrics.tsv"), separator="\t")
    pair_name = f"paired_vs_{args.ref_model.split('.')[1]}.tsv" if "." in args.ref_model else "paired.tsv"
    pair.write_csv(os.path.join(out, pair_name), separator="\t")
    if members:
        mem.write_csv(os.path.join(out, "metrics_members.tsv"), separator="\t")
    write_markdown(os.path.join(out, "results.md"), met, pair, mem, args.ref_model, args.n_boot)
    logger.info("wrote metrics.tsv, %s, results.md to %s (%.1fs)", pair_name, out, time.time() - t0)


if __name__ == "__main__":
    main()
