#!/usr/bin/env python3
"""Evaluate one splicing-predictor score column on a single MPRA benchmark.

Two evaluations are produced for one dataset (opensplice | mfass | vexseq):

1. **regression** -- per-exon Spearman rank correlation between the signed model
   score and the signed measured ``delta_psi_pct`` (percentage points). Grouped
   per exon; the headline number is the *median* per-exon rho over exons with at
   least ``--min-var-per-exon`` variants (K, default 5). The pooled Spearman over
   every variant in the stratum is reported alongside.
2. **classification** -- splice-disrupting-variant (SDV) detection. Positives are
   loss-oriented (``delta_psi_pct <= -thr`` by default, or a native label column);
   variants are ranked by the loss-oriented predicted score. The only metric is
   auPRC (average precision); the PR-curve points are saved for plotting. No AUROC.

Strata per dataset: ``all``; plus ``snv`` and ``indel`` only when the dataset
carries both (opensplice, vexseq). MFASS is SNV-only -> ``all`` only.

Single-dataset by design. Iterate the three datasets (and the ``--prefix`` output
layout) with the colocated ``evaluate_mpra.sh`` driver.

Predictions are an external file (TSV or parquet) carrying the dataset's stable
key column plus the score column named by ``--score-col``. The refined benchmark
tables live at::

    /data1/Documents/cisplice/cisplice-data/benchmark-MPRA/{dataset}.refined.GRCh38.tsv

See ``references/datasets.md`` for the column-role registry and sign convention.
"""

from __future__ import annotations

import argparse
import logging
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, precision_recall_curve

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path("/data1/Documents/cisplice/cisplice-data/benchmark-MPRA")

EFFECT_COL = "delta_psi_pct"
#: Raw per-exon table is kept down to this exon size (Spearman needs >= 2 points).
MIN_VAR_RAW = 2
#: PR curves are downsampled to at most this many points (endpoints preserved).
MAX_CURVE_POINTS = 800


@dataclass(frozen=True)
class DatasetSpec:
    """Column roles and defaults for one MPRA benchmark.

    Parameters
    ----------
    key
        Stable per-variant join key column in the refined table.
    exon_key_cols
        Columns concatenated (``:``-joined) into the per-exon grouping key.
    loss_threshold
        Default SDV loss threshold on ``delta_psi_pct`` (negative percentage
        points); positives are ``delta_psi_pct <= loss_threshold``.
    snv_rule
        How to split ``snv`` vs ``indel``: ``"mut_type"`` (``mut_type == "sub"``),
        ``"refalt"`` (``len(ref) == 1 and len(alt) == 1``), or ``None`` for a
        SNV-only dataset that has no ``indel`` stratum.
    strata_cols
        Extra refined-table columns required to evaluate ``snv_rule``.
    native_label_col
        Optional dataset-native binary SDV column (e.g. MFASS ``strong_lof``),
        usable via ``--pos-label-col`` instead of a threshold.
    """

    key: str
    exon_key_cols: tuple[str, ...]
    loss_threshold: float
    snv_rule: str | None
    strata_cols: tuple[str, ...] = ()
    native_label_col: str | None = None


#: Per-dataset registry. Documented in ``references/datasets.md``.
REGISTRY: dict[str, DatasetSpec] = {
    "opensplice": DatasetSpec(
        key="variant_id",
        exon_key_cols=("exon_id",),
        loss_threshold=-50.0,
        snv_rule="mut_type",
        strata_cols=("mut_type",),
    ),
    "mfass": DatasetSpec(
        key="id",
        exon_key_cols=("ensembl_id",),
        loss_threshold=-50.0,
        snv_rule=None,
        native_label_col="strong_lof",
    ),
    "vexseq": DatasetSpec(
        key="ID",
        exon_key_cols=("seqnames", "exon_start_1based", "exon_end_1based"),
        loss_threshold=-20.0,  # noncanonical; -50 is too sparse on VexSeq
        snv_rule="refalt",
        strata_cols=("ref", "alt"),
    ),
}


def safe_spearman(score: np.ndarray, effect: np.ndarray) -> float:
    """Return Spearman rho, or NaN when it is undefined.

    Spearman is undefined with fewer than two points or when either vector is
    constant (no rank variation). Adapted from the tsplice reference engine.

    Parameters
    ----------
    score, effect
        Paired 1-D arrays.

    Returns
    -------
    float
        Spearman rho, or ``nan``.
    """
    if score.size < 2 or np.unique(score).size < 2 or np.unique(effect).size < 2:
        return float("nan")
    return float(spearmanr(score, effect).statistic)


def is_snv_expr(spec: DatasetSpec) -> pl.Expr | None:
    """Return a boolean polars expression flagging SNVs, or ``None`` if SNV-only."""
    if spec.snv_rule is None:
        return None
    if spec.snv_rule == "mut_type":
        return pl.col("mut_type") == "sub"
    if spec.snv_rule == "refalt":
        return (pl.col("ref").str.len_chars() == 1) & (
            pl.col("alt").str.len_chars() == 1
        )
    raise ValueError(f"unknown snv_rule: {spec.snv_rule}")


def load_refined(
    spec: DatasetSpec, path: Path, pos_label_col: str | None
) -> pl.DataFrame:
    """Load the refined benchmark table, keeping only the columns this run needs.

    Returns a frame with ``variant_key``, ``effect``, ``exon_key``, an optional
    ``is_snv`` flag (absent for SNV-only datasets), and an optional
    ``native_label`` column (only when ``pos_label_col`` is requested).
    """
    need = [spec.key, EFFECT_COL, *spec.exon_key_cols, *spec.strata_cols]
    if pos_label_col:
        need.append(pos_label_col)
    need = list(dict.fromkeys(need))  # de-duplicate, preserve order
    raw = pl.read_csv(path, separator="\t", infer_schema_length=10_000, columns=need)

    exon_key = pl.concat_str(
        [pl.col(c).cast(pl.String) for c in spec.exon_key_cols], separator=":"
    )
    df = raw.with_columns(
        pl.col(spec.key).cast(pl.String).alias("variant_key"),
        pl.col(EFFECT_COL).cast(pl.Float64).alias("effect"),
        exon_key.alias("exon_key"),
    )
    snv = is_snv_expr(spec)
    if snv is not None:
        df = df.with_columns(snv.alias("is_snv"))
    if pos_label_col:
        df = df.with_columns(pl.col(pos_label_col).cast(pl.Int8).alias("native_label"))

    if df["variant_key"].n_unique() != df.height:
        raise ValueError(f"{spec.key}: not unique in refined table")
    if df["effect"].null_count():
        raise ValueError(f"{EFFECT_COL}: has null values in refined table")
    return df


def load_predictions(path: Path, key_col: str, score_col: str) -> pl.DataFrame:
    """Load an external predictions file (TSV or parquet); return key + raw score."""
    if path.suffix.lower() in (".parquet", ".pq"):
        pred = pl.read_parquet(path, columns=[key_col, score_col])
    else:
        pred = pl.read_csv(
            path, separator="\t", infer_schema_length=10_000, columns=[key_col, score_col]
        )
    pred = pred.select(
        pl.col(key_col).cast(pl.String).alias("variant_key"),
        pl.col(score_col).cast(pl.Float64).alias("raw_score"),
    )
    n_null = pred["raw_score"].null_count()
    if n_null:
        logging.warning("predictions: dropping %d rows with null score", n_null)
        pred = pred.drop_nulls("raw_score")
    if pred["variant_key"].n_unique() != pred.height:
        logging.warning("predictions: key not unique; keeping first per key")
        pred = pred.unique(subset="variant_key", keep="first")
    return pred


def add_signed_loss(df: pl.DataFrame, sign: str) -> pl.DataFrame:
    """Add ``signed`` (inclusion-oriented) and ``loss`` (loss-oriented) columns.

    ``signed`` is correlated against ``delta_psi_pct`` for regression (a good
    model scores a positive rho); ``loss`` ranks SDVs for classification (larger =
    more predicted loss).

    ``--score-sign inclusion``: raw ``+score`` means more inclusion, so
    ``signed = raw`` and ``loss = -raw``. ``--score-sign loss_positive``: raw
    ``+score`` means more predicted loss, so ``signed = -raw`` and ``loss = raw``.
    """
    if sign == "inclusion":
        return df.with_columns(
            pl.col("raw_score").alias("signed"),
            (-pl.col("raw_score")).alias("loss"),
        )
    if sign == "loss_positive":
        return df.with_columns(
            (-pl.col("raw_score")).alias("signed"),
            pl.col("raw_score").alias("loss"),
        )
    raise ValueError(f"unknown score-sign: {sign}")


def stratum_defs(df: pl.DataFrame) -> list[tuple[str, pl.Expr]]:
    """Return the ``(name, mask)`` strata for this frame (all / snv / indel).

    The ``is_snv`` column is present iff the dataset defines an SNV/indel split
    (SNV-only datasets get ``all`` alone).
    """
    defs: list[tuple[str, pl.Expr]] = [("all", pl.lit(True))]
    if "is_snv" in df.columns:
        defs.append(("snv", pl.col("is_snv")))
        defs.append(("indel", ~pl.col("is_snv")))
    return defs


# --------------------------------------------------------------------------- #
# regression: per-exon Spearman
# --------------------------------------------------------------------------- #

_PER_EXON_SCHEMA = {
    "exon_key": pl.String,
    "stratum": pl.String,
    "n_var": pl.Int64,
    "rho": pl.Float64,
}


def per_exon_spearman(sub: pl.DataFrame, stratum: str) -> pl.DataFrame:
    """Signed within-exon Spearman rho for every exon with ``n_var >= MIN_VAR_RAW``."""
    rows: list[dict[str, object]] = []
    for group in sub.partition_by("exon_key", maintain_order=False):
        if group.height < MIN_VAR_RAW:
            continue
        rho = safe_spearman(
            group["signed"].to_numpy().astype(np.float64),
            group["effect"].to_numpy().astype(np.float64),
        )
        rows.append(
            {
                "exon_key": str(group["exon_key"][0]),
                "stratum": stratum,
                "n_var": group.height,
                "rho": rho,
            }
        )
    return pl.DataFrame(rows, schema=_PER_EXON_SCHEMA)


def regression_stratum(
    sub: pl.DataFrame, model: str, stratum: str, min_var: int
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Per-exon rho table plus the summary row for one stratum."""
    per_exon = per_exon_spearman(sub, stratum)
    kept = per_exon.filter(
        pl.col("rho").is_finite() & (pl.col("n_var") >= min_var)
    )
    pooled = safe_spearman(
        sub["signed"].to_numpy().astype(np.float64),
        sub["effect"].to_numpy().astype(np.float64),
    )
    n_exons_total = per_exon.filter(pl.col("rho").is_finite()).height
    logging.info(
        "  [regression] %-6s n=%d exons(n>=2)=%d exons(n>=%d)=%d median_scc=%.4f pooled=%.4f",
        stratum,
        sub.height,
        n_exons_total,
        min_var,
        kept.height,
        kept["rho"].median() if kept.height else float("nan"),
        pooled,
    )
    summary = {
        "stratum": stratum,
        "model": model,
        "n": sub.height,
        "n_exons_kept": kept.height,
        "median_scc": float(kept["rho"].median()) if kept.height else float("nan"),
        "pooled_scc": pooled,
    }
    return per_exon, summary


# --------------------------------------------------------------------------- #
# classification: SDV detection auPRC
# --------------------------------------------------------------------------- #

def downsample_curve(
    recall: np.ndarray, precision: np.ndarray, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Downsample a PR curve to ``MAX_CURVE_POINTS`` while preserving endpoints.

    ``precision_recall_curve`` returns one fewer threshold than points; the final
    point (precision=1, recall=0) has no threshold, padded here with NaN.
    """
    thr = np.append(thresholds.astype(np.float64), np.nan)
    if recall.size <= MAX_CURVE_POINTS:
        return recall, precision, thr
    idx = np.unique(np.linspace(0, recall.size - 1, MAX_CURVE_POINTS).astype(int))
    return recall[idx], precision[idx], thr[idx]


def classification_stratum(
    sub: pl.DataFrame,
    model: str,
    stratum: str,
    threshold: float,
    pos_label_col: str | None,
) -> tuple[pl.DataFrame | None, dict[str, object] | None]:
    """auPRC + PR-curve points for one stratum, or ``(None, None)`` if degenerate."""
    if pos_label_col:
        y = sub["native_label"].to_numpy().astype(int)
    else:
        y = (sub["effect"] <= threshold).cast(pl.Int8).to_numpy().astype(int)
    n = int(y.size)
    n_pos = int(y.sum())
    prevalence = n_pos / n if n else float("nan")
    if not 0 < n_pos < n:
        logging.info(
            "  [classification] %-6s SKIP n=%d n_pos=%d (need 0 < n_pos < n)",
            stratum,
            n,
            n_pos,
        )
        return None, None

    loss = sub["loss"].to_numpy().astype(np.float64)
    auprc = float(average_precision_score(y, loss))
    precision, recall, thresholds = precision_recall_curve(y, loss)
    recall, precision, thr = downsample_curve(recall, precision, thresholds)
    logging.info(
        "  [classification] %-6s n=%d n_pos=%d prevalence=%.4f auPRC=%.4f",
        stratum,
        n,
        n_pos,
        prevalence,
        auprc,
    )
    pr_points = pl.DataFrame(
        {
            "stratum": stratum,
            "recall": recall.astype(np.float64),
            "precision": precision.astype(np.float64),
            "threshold": thr,
        }
    )
    summary = {
        "stratum": stratum,
        "model": model,
        "n": n,
        "n_pos": n_pos,
        "prevalence": prevalence,
        "auprc": auprc,
    }
    return pr_points, summary


# --------------------------------------------------------------------------- #
# markdown reports (regenerated across every model present in the dir)
# --------------------------------------------------------------------------- #

def _fmt(value: object) -> str:
    """Format one cell for a markdown table."""
    if isinstance(value, float):
        if value != value:  # NaN
            return "NA"
        return f"{value:.4f}"
    return str(value)


def df_to_markdown(df: pl.DataFrame) -> str:
    """Render a small polars frame as a GitHub-flavored markdown table."""
    cols = df.columns
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in df.iter_rows():
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(lines)


def render_regression_md(out_dir: Path, dataset: str, min_var: int) -> None:
    """Rebuild ``regression_results.md`` tabulating every model in ``regression/``."""
    reg_dir = out_dir / "regression"
    summaries = sorted(reg_dir.glob("*.regression_summary.tsv"))
    if not summaries:
        return
    table = pl.concat([pl.read_csv(p, separator="\t") for p in summaries])
    table = table.select(
        "model", "stratum", "n", "n_exons_kept", "median_scc", "pooled_scc"
    ).sort("model", "stratum")
    lines = [
        f"# Regression (per-exon Spearman) -- {dataset}",
        "",
        f"Signed model score vs signed `delta_psi_pct`, grouped per exon. "
        f"**median_scc** = median per-exon Spearman over exons with >= {min_var} "
        f"variants; **pooled_scc** = Spearman over all variants in the stratum.",
        "",
        df_to_markdown(table),
        "",
        "## Figures",
        "",
    ]
    for model in table["model"].unique(maintain_order=True):
        lines.append(f"### {model}")
        lines.append("")
        lines.append(
            f"![per-exon rho: {model}](regression/spearman-per-exon_{model}.jpg)"
        )
        lines.append("")
    (out_dir / "regression_results.md").write_text("\n".join(lines))


def render_classification_md(out_dir: Path, dataset: str) -> None:
    """Rebuild ``classification_results.md`` tabulating every model present."""
    cls_dir = out_dir / "classification"
    summaries = sorted(cls_dir.glob("*.classification_summary.tsv"))
    if not summaries:
        return
    table = pl.concat([pl.read_csv(p, separator="\t") for p in summaries])
    table = table.select(
        "model", "stratum", "n", "n_pos", "prevalence", "auprc"
    ).sort("model", "stratum")
    lines = [
        f"# Classification (SDV detection, auPRC) -- {dataset}",
        "",
        "Splice-disrupting-variant detection. Positives are loss-oriented; "
        "variants ranked by loss-oriented score. Metric = auPRC (average precision).",
        "",
        df_to_markdown(table),
        "",
        "## Figures",
        "",
    ]
    for model in table["model"].unique(maintain_order=True):
        lines.append(f"### {model}")
        lines.append("")
        lines.append(f"![PR curves: {model}](classification/pr-curves_{model}.jpg)")
        lines.append("")
    (out_dir / "classification_results.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------- #
# plotting (best-effort subprocess calls into the colocated plot scripts)
# --------------------------------------------------------------------------- #

def run_plot(script: str, args: list[str]) -> None:
    """Invoke a colocated plot script; log a warning instead of failing on error."""
    cmd = [sys.executable, str(SCRIPT_DIR / script), *args]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        logging.warning("plot %s failed: %s", script, exc.stderr.strip() or exc)
    except FileNotFoundError:
        logging.warning("plot script not found: %s", script)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(REGISTRY), required=True)
    parser.add_argument(
        "--predictions", required=True, help="external TSV/parquet: key + score column"
    )
    parser.add_argument(
        "--score-col", required=True, help="prediction column to evaluate"
    )
    parser.add_argument(
        "--score-sign",
        choices=("inclusion", "loss_positive"),
        default="inclusion",
        help="inclusion: +score = more inclusion (correlate directly); "
        "loss_positive: +score = more predicted loss (negate for Spearman)",
    )
    parser.add_argument(
        "--pred-key-col",
        default=None,
        help="key column in the predictions file (default = dataset key)",
    )
    parser.add_argument(
        "--model-name", default=None, help="output stem + table label (default = score-col)"
    )
    parser.add_argument("--min-var-per-exon", type=int, default=5, help="K (default 5)")
    parser.add_argument(
        "--pos-threshold",
        type=float,
        default=None,
        help="override SDV loss threshold on delta_psi_pct (else dataset default)",
    )
    parser.add_argument(
        "--pos-label-col",
        default=None,
        help="use a native binary label column (e.g. MFASS strong_lof) instead of a threshold",
    )
    parser.add_argument("--out", required=True, help="output directory (single dataset)")
    parser.add_argument(
        "--refined",
        default=None,
        help="override refined-table path (default = canonical benchmark-MPRA path)",
    )
    parser.add_argument("--no-plots", action="store_true", help="skip figure rendering")
    return parser.parse_args()


def main() -> None:
    """Run both evaluations for one dataset and write all artifacts under ``--out``."""
    args = parse_args()
    start = time.time()
    spec = REGISTRY[args.dataset]
    model = args.model_name or args.score_col
    min_var = args.min_var_per_exon
    threshold = args.pos_threshold if args.pos_threshold is not None else spec.loss_threshold
    key_col = args.pred_key_col or spec.key

    out_dir = Path(args.out).expanduser().resolve()
    reg_dir = out_dir / "regression"
    cls_dir = out_dir / "classification"
    for directory in (reg_dir, cls_dir):
        directory.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out_dir / f"{model}.evaluate.log", mode="w"),
        ],
    )
    logging.info("command=%s", shlex.join(sys.argv))
    logging.info("cwd=%s", Path.cwd())
    logging.info("dataset=%s model=%s out=%s", args.dataset, model, out_dir)

    refined = (
        Path(args.refined).expanduser().resolve()
        if args.refined
        else DEFAULT_DATA_ROOT / f"{args.dataset}.refined.GRCh38.tsv"
    )
    logging.info("refined=%s", refined)
    df = load_refined(spec, refined, args.pos_label_col)
    logging.info("refined rows=%d exons=%d", df.height, df["exon_key"].n_unique())

    pred = load_predictions(Path(args.predictions).expanduser(), key_col, args.score_col)
    merged = df.join(pred, on="variant_key", how="inner")
    logging.info(
        "join: matched %d / %d refined rows (%.1f%%) via key=%s",
        merged.height,
        df.height,
        100.0 * merged.height / df.height if df.height else 0.0,
        key_col,
    )
    if merged.is_empty():
        raise ValueError("no rows after join -- check --pred-key-col / --score-col")
    merged = add_signed_loss(merged, args.score_sign)

    if args.pos_label_col:
        logging.info("SDV positives from native label column '%s'", args.pos_label_col)
    else:
        logging.info("SDV positives from delta_psi_pct <= %.1f", threshold)
        if args.dataset == "vexseq":
            logging.warning(
                "VexSeq uses a NONCANONICAL loss threshold (delta_psi_pct <= %.1f); "
                "state this in tables/captions.",
                threshold,
            )

    strata = stratum_defs(merged)
    logging.info("strata: %s", ", ".join(name for name, _ in strata))

    per_exon_all: list[pl.DataFrame] = []
    reg_summaries: list[dict[str, object]] = []
    pr_all: list[pl.DataFrame] = []
    cls_summaries: list[dict[str, object]] = []

    for name, mask in strata:
        sub = merged.filter(mask)
        if sub.is_empty():
            logging.info("stratum %s empty -- skipped", name)
            continue
        per_exon, reg_row = regression_stratum(sub, model, name, min_var)
        per_exon_all.append(per_exon)
        reg_summaries.append(reg_row)

        pr_points, cls_row = classification_stratum(
            sub, model, name, threshold, args.pos_label_col
        )
        if pr_points is not None and cls_row is not None:
            pr_all.append(pr_points)
            cls_summaries.append(cls_row)

    # ---- regression artifacts -------------------------------------------- #
    per_exon_tbl = (
        pl.concat(per_exon_all) if per_exon_all else pl.DataFrame(schema=_PER_EXON_SCHEMA)
    )
    per_exon_tbl.write_csv(reg_dir / f"{model}.per_exon_spearman.tsv", separator="\t")
    reg_summary_tbl = pl.DataFrame(reg_summaries)
    reg_summary_tbl.write_csv(reg_dir / f"{model}.regression_summary.tsv", separator="\t")
    # plotdata: the per-exon rows actually plotted (finite rho, n_var >= K)
    plotdata = per_exon_tbl.filter(
        pl.col("rho").is_finite() & (pl.col("n_var") >= min_var)
    ).with_columns(pl.lit(model).alias("model"))
    plotdata.select("model", "stratum", "exon_key", "n_var", "rho").write_csv(
        reg_dir / f"{model}.regression.plotdata.tsv", separator="\t"
    )

    # ---- classification artifacts ---------------------------------------- #
    pr_tbl = (
        pl.concat(pr_all)
        if pr_all
        else pl.DataFrame(schema={"stratum": pl.String, "recall": pl.Float64,
                                  "precision": pl.Float64, "threshold": pl.Float64})
    )
    pr_tbl.write_csv(cls_dir / f"{model}.pr_points.tsv", separator="\t")
    cls_summary_tbl = pl.DataFrame(cls_summaries)
    cls_summary_tbl.write_csv(
        cls_dir / f"{model}.classification_summary.tsv", separator="\t"
    )
    # plotdata: curve points joined to per-stratum prevalence + auprc for annotation
    if cls_summaries:
        cls_plotdata = pr_tbl.join(
            cls_summary_tbl.select("stratum", "prevalence", "auprc"),
            on="stratum",
            how="left",
        ).with_columns(pl.lit(model).alias("model"))
    else:
        cls_plotdata = pl.DataFrame(
            schema={"model": pl.String, "stratum": pl.String, "recall": pl.Float64,
                    "precision": pl.Float64, "threshold": pl.Float64,
                    "prevalence": pl.Float64, "auprc": pl.Float64}
        )
    cls_plotdata.write_csv(
        cls_dir / f"{model}.classification.plotdata.tsv", separator="\t"
    )

    # ---- figures + markdown reports -------------------------------------- #
    if not args.no_plots:
        if not plotdata.is_empty():
            run_plot(
                "plot_per_exon_spearman.py",
                [
                    "--plotdata", str(reg_dir / f"{model}.regression.plotdata.tsv"),
                    "--summary", str(reg_dir / f"{model}.regression_summary.tsv"),
                    "--out-prefix", str(reg_dir / f"spearman-per-exon_{model}"),
                    "--model-name", model,
                    "--min-var-per-exon", str(min_var),
                ],
            )
        if not cls_plotdata.is_empty():
            run_plot(
                "plot_pr_curves.py",
                [
                    "--plotdata", str(cls_dir / f"{model}.classification.plotdata.tsv"),
                    "--summary", str(cls_dir / f"{model}.classification_summary.tsv"),
                    "--out-prefix", str(cls_dir / f"pr-curves_{model}"),
                    "--model-name", model,
                ],
            )

    render_regression_md(out_dir, args.dataset, min_var)
    render_classification_md(out_dir, args.dataset)

    logging.info("done runtime_seconds=%.1f", time.time() - start)


if __name__ == "__main__":
    main()
