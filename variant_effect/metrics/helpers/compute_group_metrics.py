#!/usr/bin/env python3
"""Compute model performance within one variant-grouping axis.

Scores are normalized internally to the orientation required by each metric:
inclusion-positive for signed delta-PSI correlations and loss-positive for SDV
classification. Confidence intervals use an exon-block bootstrap.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score


LOGGER = logging.getLogger(__name__)

AXIS_COLUMNS = {
    "location": "location_group",
    "consequence": "protein_consequence",
    "codon_phase": "codon_phase",
    "sense_substitution": "sense_substitution",
    "donor_distance": "donor_distance_bin",
    "acceptor_distance": "acceptor_distance_bin",
}
METRICS = ("pooled_spearman", "median_exon_spearman", "auprc")
ARM_PAIRS = (("base", "mrna"), ("base", "lncrna"), ("mrna", "lncrna"))
CONSEQUENCE_GROUPS = (
    "missense",
    "synonymous",
    "stop_gain",
    "start_loss",
    "stop_loss",
)
METRIC_COLUMNS = (
    "dataset",
    "axis",
    "group",
    "model",
    "family",
    "arm",
    "is_ensemble",
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "n",
    "n_pos",
    "n_neg",
    "prevalence",
    "n_exons_total",
    "n_exons_metric",
)
DELTA_COLUMNS = (
    "dataset",
    "axis",
    "group",
    "family",
    "metric",
    "reference_model",
    "reference_arm",
    "comparison_model",
    "comparison_arm",
    "delta",
    "ci_low",
    "ci_high",
    "n",
    "n_pos",
    "n_neg",
    "prevalence",
    "n_exons_total",
    "n_exons_metric",
)


@dataclass(frozen=True)
class MetricResult:
    """Point metrics and their eligibility counts."""

    values: dict[str, float]
    n_exons_total: int
    n_exons_metric: dict[str, int]


@dataclass(frozen=True)
class RankPlan:
    """Reusable ordering and tie boundaries for weighted ranks."""

    order: np.ndarray
    group_starts: np.ndarray
    group_sizes: np.ndarray


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Compute metrics for one dataset and grouping axis."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--grouped-variants", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--axis", required=True, choices=tuple(AXIS_COLUMNS))
    parser.add_argument("--output-metrics", required=True, type=Path)
    parser.add_argument("--output-deltas", required=True, type=Path)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-exon-variants", type=int, default=5)
    parser.add_argument("--min-class-count", type=int, default=20)
    args = parser.parse_args(argv)
    if args.n_bootstrap < 0:
        parser.error("--n-bootstrap must be nonnegative")
    if args.min_exon_variants < 2:
        parser.error("--min-exon-variants must be at least 2")
    if args.min_class_count < 1:
        parser.error("--min-class-count must be positive")
    return args


def configure_logging(output_path: Path) -> None:
    """Log to stderr and beside the primary output file."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_path.with_suffix(".log")
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[stream, file_handler],
        force=True,
    )


def _average_ranks(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return average ranks for observations repeated by integer weights."""

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    sorted_weights = weights[order]
    ranks = np.empty(values.size, dtype=float)
    cumulative = 0.0
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        tie_weight = float(sorted_weights[start:end].sum())
        rank = cumulative + (tie_weight + 1.0) / 2.0
        ranks[order[start:end]] = rank
        cumulative += tie_weight
        start = end
    return ranks


def weighted_spearman(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Compute Spearman correlation, optionally for repeated observations.

    Integer ``weights`` are treated exactly as replication counts. Rows with a
    zero weight are removed before ranking.
    """

    if weights is None:
        weights = np.ones(x.size, dtype=np.int64)
    mask = np.isfinite(x) & np.isfinite(y) & (weights > 0)
    x = np.asarray(x[mask], dtype=float)
    y = np.asarray(y[mask], dtype=float)
    weights = np.asarray(weights[mask], dtype=np.int64)
    if x.size < 2 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan")
    rank_x = _average_ranks(x, weights)
    rank_y = _average_ranks(y, weights)
    total_weight = float(weights.sum())
    mean_x = float(np.dot(weights, rank_x) / total_weight)
    mean_y = float(np.dot(weights, rank_y) / total_weight)
    centered_x = rank_x - mean_x
    centered_y = rank_y - mean_y
    covariance = float(np.dot(weights, centered_x * centered_y))
    variance_x = float(np.dot(weights, centered_x**2))
    variance_y = float(np.dot(weights, centered_y**2))
    if variance_x <= 0.0 or variance_y <= 0.0:
        return float("nan")
    return covariance / np.sqrt(variance_x * variance_y)


def _rank_plan(values: np.ndarray, descending: bool = False) -> RankPlan:
    """Precompute one stable value ordering and its tie groups."""

    order = np.argsort(values, kind="mergesort")
    if descending:
        order = order[::-1]
    sorted_values = values[order]
    group_starts = np.r_[
        0,
        np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1,
    ]
    group_sizes = np.diff(np.r_[group_starts, values.size])
    return RankPlan(order, group_starts, group_sizes)


def _planned_ranks(weights: np.ndarray, plan: RankPlan) -> np.ndarray:
    """Calculate weighted average ranks using a precomputed value order."""

    sorted_weights = weights[plan.order]
    group_weights = np.add.reduceat(sorted_weights, plan.group_starts)
    cumulative_before = np.r_[0, np.cumsum(group_weights)[:-1]]
    group_ranks = cumulative_before + (group_weights + 1.0) / 2.0
    sorted_ranks = np.repeat(group_ranks, plan.group_sizes)
    ranks = np.empty(weights.size, dtype=float)
    ranks[plan.order] = sorted_ranks
    return ranks


def _planned_spearman(
    weights: np.ndarray,
    x_plan: RankPlan,
    y_plan: RankPlan,
) -> float:
    """Compute replicated-observation Spearman from reusable rank plans."""

    if int(weights.sum()) < 2:
        return float("nan")
    rank_x = _planned_ranks(weights, x_plan)
    rank_y = _planned_ranks(weights, y_plan)
    total_weight = float(weights.sum())
    mean_x = float(np.dot(weights, rank_x) / total_weight)
    mean_y = float(np.dot(weights, rank_y) / total_weight)
    centered_x = rank_x - mean_x
    centered_y = rank_y - mean_y
    variance_x = float(np.dot(weights, centered_x**2))
    variance_y = float(np.dot(weights, centered_y**2))
    if variance_x <= 0.0 or variance_y <= 0.0:
        return float("nan")
    covariance = float(np.dot(weights, centered_x * centered_y))
    return covariance / np.sqrt(variance_x * variance_y)


def _planned_average_precision(
    labels: np.ndarray,
    weights: np.ndarray,
    score_plan: RankPlan,
    min_class_count: int,
) -> float:
    """Compute weighted average precision without repeatedly sorting scores."""

    sorted_weights = weights[score_plan.order]
    sorted_positive_weights = sorted_weights * labels[score_plan.order]
    group_total = np.add.reduceat(sorted_weights, score_plan.group_starts)
    group_positive = np.add.reduceat(
        sorted_positive_weights,
        score_plan.group_starts,
    )
    n_pos = int(group_positive.sum())
    n_neg = int(group_total.sum()) - n_pos
    if n_pos < min_class_count or n_neg < min_class_count:
        return float("nan")
    cumulative_positive = np.cumsum(group_positive)
    cumulative_total = np.cumsum(group_total)
    precision = np.divide(
        cumulative_positive,
        cumulative_total,
        out=np.zeros_like(cumulative_positive, dtype=float),
        where=cumulative_total > 0,
    )
    return float(np.dot(group_positive / n_pos, precision))


def orient_scores(score: np.ndarray, direction: str) -> tuple[np.ndarray, np.ndarray]:
    """Return inclusion-positive and loss-positive score arrays."""

    if direction == "inclusion_positive":
        return score, -score
    if direction == "loss_positive":
        return -score, score
    raise ValueError(
        "score_direction must be 'inclusion_positive' or 'loss_positive'; "
        f"received {direction!r}"
    )


def _encode_exons(exons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode exon identifiers as consecutive integers."""

    unique, inverse = np.unique(exons.astype(str), return_inverse=True)
    return unique, inverse


def _exon_correlations(
    score: np.ndarray,
    delta: np.ndarray,
    exon_codes: np.ndarray,
    n_exons: int,
    min_exon_variants: int,
) -> np.ndarray:
    """Compute one within-exon Spearman correlation per eligible exon."""

    correlations = np.full(n_exons, np.nan, dtype=float)
    if exon_codes.size == 0:
        return correlations
    order = np.argsort(exon_codes, kind="stable")
    sorted_codes = exon_codes[order]
    starts = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1]
    ends = np.r_[starts[1:], sorted_codes.size]
    for start, end in zip(starts, ends):
        if int(end - start) < min_exon_variants:
            continue
        indices = order[start:end]
        exon_code = int(sorted_codes[start])
        correlations[exon_code] = weighted_spearman(
            score[indices], delta[indices]
        )
    return correlations


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Return the median of values repeated by integer weights."""

    mask = np.isfinite(values) & (weights > 0)
    if not np.any(mask):
        return float("nan")
    values = values[mask]
    weights = weights[mask]
    order = np.argsort(values, kind="mergesort")
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    total = int(cumulative[-1])
    left = values[np.searchsorted(cumulative, (total + 1) // 2, side="left")]
    right = values[np.searchsorted(cumulative, total // 2 + 1, side="left")]
    return float((left + right) / 2.0)


def calculate_metrics(
    inclusion_score: np.ndarray,
    loss_score: np.ndarray,
    delta: np.ndarray,
    sdv: np.ndarray,
    exons: np.ndarray,
    min_exon_variants: int,
    min_class_count: int,
    row_weights: np.ndarray | None = None,
    exon_weights: np.ndarray | None = None,
) -> MetricResult:
    """Calculate the three planned metrics for one model and stratum."""

    _, exon_codes = _encode_exons(exons)
    n_exons = int(exon_codes.max() + 1) if exon_codes.size else 0
    exon_rho = _exon_correlations(
        inclusion_score,
        delta,
        exon_codes,
        n_exons,
        min_exon_variants,
    )
    if row_weights is None:
        row_weights = np.ones(inclusion_score.size, dtype=np.int64)
    if exon_weights is None:
        exon_weights = np.ones(n_exons, dtype=np.int64)
    pooled = weighted_spearman(inclusion_score, delta, row_weights)
    median_exon = _weighted_median(exon_rho, exon_weights)

    positive_weight = int(row_weights[sdv].sum())
    negative_weight = int(row_weights[~sdv].sum())
    auprc = float("nan")
    if positive_weight >= min_class_count and negative_weight >= min_class_count:
        auprc = float(
            average_precision_score(sdv, loss_score, sample_weight=row_weights)
        )
    values = {
        "pooled_spearman": pooled,
        "median_exon_spearman": median_exon,
        "auprc": auprc,
    }
    n_valid_exons = int(np.isfinite(exon_rho).sum())
    n_exons_metric = {
        "pooled_spearman": n_exons,
        "median_exon_spearman": n_valid_exons,
        "auprc": n_exons,
    }
    return MetricResult(values, n_exons, n_exons_metric)


def _bootstrap_seed(seed: int, *parts: str) -> int:
    """Derive a stable, order-independent RNG seed for one result row."""

    text = "\x1f".join((str(seed), *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def bootstrap_metrics(
    inclusion_score: np.ndarray,
    loss_score: np.ndarray,
    delta: np.ndarray,
    sdv: np.ndarray,
    exons: np.ndarray,
    min_exon_variants: int,
    min_class_count: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Return percentile CIs from an exon-block bootstrap."""

    if n_bootstrap == 0:
        return {metric: (float("nan"), float("nan")) for metric in METRICS}
    unique_exons, exon_codes = _encode_exons(exons)
    n_exons = unique_exons.size
    if n_exons == 0:
        return {metric: (float("nan"), float("nan")) for metric in METRICS}
    exon_rho = _exon_correlations(
        inclusion_score,
        delta,
        exon_codes,
        n_exons,
        min_exon_variants,
    )
    inclusion_plan = _rank_plan(inclusion_score)
    delta_plan = _rank_plan(delta)
    loss_plan = _rank_plan(loss_score, descending=True)
    auprc_eligible = (
        int(sdv.sum()) >= min_class_count
        and int((~sdv).sum()) >= min_class_count
    )
    rng = np.random.default_rng(seed)
    samples = {metric: np.full(n_bootstrap, np.nan) for metric in METRICS}
    for bootstrap_index in range(n_bootstrap):
        sampled = rng.integers(0, n_exons, size=n_exons)
        exon_weights = np.bincount(sampled, minlength=n_exons)
        row_weights = exon_weights[exon_codes]
        samples["pooled_spearman"][bootstrap_index] = _planned_spearman(
            row_weights,
            inclusion_plan,
            delta_plan,
        )
        samples["median_exon_spearman"][bootstrap_index] = _weighted_median(
            exon_rho,
            exon_weights,
        )
        if auprc_eligible:
            samples["auprc"][bootstrap_index] = _planned_average_precision(
                sdv,
                row_weights,
                loss_plan,
                min_class_count,
            )
    intervals: dict[str, tuple[float, float]] = {}
    for metric, values in samples.items():
        finite = values[np.isfinite(values)]
        intervals[metric] = (
            (float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975)))
            if finite.size
            else (float("nan"), float("nan"))
        )
    return intervals


def bootstrap_deltas(
    score_a: np.ndarray,
    direction_a: str,
    score_b: np.ndarray,
    direction_b: str,
    delta: np.ndarray,
    sdv: np.ndarray,
    exons: np.ndarray,
    min_exon_variants: int,
    min_class_count: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Return paired-bootstrap CIs for model-B minus model-A metrics."""

    if n_bootstrap == 0:
        return {metric: (float("nan"), float("nan")) for metric in METRICS}
    inclusion_a, loss_a = orient_scores(score_a, direction_a)
    inclusion_b, loss_b = orient_scores(score_b, direction_b)
    unique_exons, exon_codes = _encode_exons(exons)
    n_exons = unique_exons.size
    exon_rho_a = _exon_correlations(
        inclusion_a,
        delta,
        exon_codes,
        n_exons,
        min_exon_variants,
    )
    exon_rho_b = _exon_correlations(
        inclusion_b,
        delta,
        exon_codes,
        n_exons,
        min_exon_variants,
    )
    paired_exon_mask = np.isfinite(exon_rho_a) & np.isfinite(exon_rho_b)
    exon_rho_a = np.where(paired_exon_mask, exon_rho_a, np.nan)
    exon_rho_b = np.where(paired_exon_mask, exon_rho_b, np.nan)
    delta_plan = _rank_plan(delta)
    inclusion_plan_a = _rank_plan(inclusion_a)
    inclusion_plan_b = _rank_plan(inclusion_b)
    loss_plan_a = _rank_plan(loss_a, descending=True)
    loss_plan_b = _rank_plan(loss_b, descending=True)
    auprc_eligible = (
        int(sdv.sum()) >= min_class_count
        and int((~sdv).sum()) >= min_class_count
    )
    rng = np.random.default_rng(seed)
    samples = {metric: np.full(n_bootstrap, np.nan) for metric in METRICS}
    for bootstrap_index in range(n_bootstrap):
        sampled = rng.integers(0, n_exons, size=n_exons)
        exon_weights = np.bincount(sampled, minlength=n_exons)
        row_weights = exon_weights[exon_codes]
        pooled_a = _planned_spearman(
            row_weights,
            inclusion_plan_a,
            delta_plan,
        )
        pooled_b = _planned_spearman(
            row_weights,
            inclusion_plan_b,
            delta_plan,
        )
        median_a = _weighted_median(exon_rho_a, exon_weights)
        median_b = _weighted_median(exon_rho_b, exon_weights)
        auprc_a = float("nan")
        auprc_b = float("nan")
        if auprc_eligible:
            auprc_a = _planned_average_precision(
                sdv,
                row_weights,
                loss_plan_a,
                min_class_count,
            )
            auprc_b = _planned_average_precision(
                sdv,
                row_weights,
                loss_plan_b,
                min_class_count,
            )
        samples["pooled_spearman"][bootstrap_index] = pooled_b - pooled_a
        samples["median_exon_spearman"][bootstrap_index] = median_b - median_a
        samples["auprc"][bootstrap_index] = auprc_b - auprc_a
    intervals: dict[str, tuple[float, float]] = {}
    for metric, values in samples.items():
        finite = values[np.isfinite(values)]
        intervals[metric] = (
            (float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975)))
            if finite.size
            else (float("nan"), float("nan"))
        )
    return intervals


def _infer_family(model: str) -> str:
    """Infer model family when prediction metadata omits it."""

    return "pangolin" if model.lower().startswith("pangolin") else "spliceai"


def _infer_arm(model: str) -> str:
    """Infer training arm when prediction metadata omits it."""

    model_lower = model.lower()
    if "lncrna" in model_lower:
        return "lncrna"
    if "mrna" in model_lower:
        return "mrna"
    return "base"


def _prepare_input(
    grouped_path: Path,
    predictions_path: Path,
    axis: str,
) -> pl.DataFrame:
    """Read, validate, filter, and join grouped variants to predictions."""

    group_column = AXIS_COLUMNS[axis]
    variants = pl.read_parquet(grouped_path)
    required_variants = {
        "variant_key",
        "exon_key",
        "delta_psi_pct",
        "sdv",
        "location_group",
        group_column,
    }
    missing = required_variants - set(variants.columns)
    if missing:
        raise ValueError(f"Grouped variants missing columns: {sorted(missing)}")
    variants = variants.select(
        "variant_key",
        "exon_key",
        "delta_psi_pct",
        "sdv",
        "location_group",
        pl.col(group_column).cast(pl.String).alias("group"),
    )
    if axis != "location":
        variants = variants.filter(pl.col("location_group") == "exonic_nonsplice")
    if axis == "consequence":
        variants = variants.filter(pl.col("group").is_in(CONSEQUENCE_GROUPS))
    variants = variants.filter(pl.col("group").is_not_null())

    predictions = pl.read_parquet(predictions_path)
    required_predictions = {
        "variant_key",
        "model",
        "score",
        "score_direction",
        "is_ensemble",
    }
    missing = required_predictions - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions missing columns: {sorted(missing)}")
    optional = [column for column in ("family", "arm") if column in predictions.columns]
    predictions = predictions.select(*required_predictions, *optional)
    if "family" not in predictions.columns:
        predictions = predictions.with_columns(
            pl.col("model")
            .map_elements(_infer_family, return_dtype=pl.String)
            .alias("family")
        )
    if "arm" not in predictions.columns:
        predictions = predictions.with_columns(
            pl.col("model")
            .map_elements(_infer_arm, return_dtype=pl.String)
            .alias("arm")
        )
    joined = (
        variants.with_columns(pl.col("variant_key").cast(pl.String))
        .join(
            predictions.with_columns(pl.col("variant_key").cast(pl.String)),
            on="variant_key",
            how="inner",
        )
        .drop_nulls(
            ["exon_key", "delta_psi_pct", "sdv", "score", "score_direction"]
        )
        .with_columns(
            pl.col("delta_psi_pct").cast(pl.Float64),
            pl.col("score").cast(pl.Float64),
            pl.col("sdv").cast(pl.Boolean),
        )
        .filter(
            pl.col("delta_psi_pct").is_finite()
            & pl.col("score").is_finite()
        )
    )
    return joined


def _arrays(
    frame: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract score, delta, SDV, and exon arrays from a model frame."""

    return (
        frame["score"].cast(pl.Float64).to_numpy(),
        frame["delta_psi_pct"].cast(pl.Float64).to_numpy(),
        frame["sdv"].cast(pl.Boolean).to_numpy(),
        frame["exon_key"].cast(pl.String).to_numpy(),
    )


def _one_value(frame: pl.DataFrame, column: str) -> object:
    """Return the sole unique value in a metadata column."""

    values = frame[column].unique().to_list()
    if len(values) != 1:
        raise ValueError(f"Expected one {column} value, found {values}")
    return values[0]


def _metric_rows(
    joined: pl.DataFrame,
    dataset: str,
    axis: str,
    n_bootstrap: int,
    seed: int,
    min_exon_variants: int,
    min_class_count: int,
) -> list[dict[str, object]]:
    """Calculate long-format metric rows."""

    rows: list[dict[str, object]] = []
    for (group, model), frame in joined.group_by("group", "model", maintain_order=True):
        group = str(group)
        model = str(model)
        score, delta, sdv, exons = _arrays(frame)
        direction = str(_one_value(frame, "score_direction"))
        family = str(_one_value(frame, "family"))
        arm = str(_one_value(frame, "arm"))
        is_ensemble = bool(_one_value(frame, "is_ensemble"))
        inclusion_score, loss_score = orient_scores(score, direction)
        result = calculate_metrics(
            inclusion_score,
            loss_score,
            delta,
            sdv,
            exons,
            min_exon_variants,
            min_class_count,
        )
        intervals = (
            bootstrap_metrics(
                inclusion_score,
                loss_score,
                delta,
                sdv,
                exons,
                min_exon_variants,
                min_class_count,
                n_bootstrap,
                _bootstrap_seed(seed, dataset, axis, group, model),
            )
            if is_ensemble
            else {metric: (float("nan"), float("nan")) for metric in METRICS}
        )
        n = frame.height
        n_pos = int(sdv.sum())
        n_neg = n - n_pos
        for metric in METRICS:
            rows.append(
                {
                    "dataset": dataset,
                    "axis": axis,
                    "group": group,
                    "model": model,
                    "family": family,
                    "arm": arm,
                    "is_ensemble": is_ensemble,
                    "metric": metric,
                    "value": result.values[metric],
                    "ci_low": intervals[metric][0],
                    "ci_high": intervals[metric][1],
                    "n": n,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "prevalence": n_pos / n if n else float("nan"),
                    "n_exons_total": result.n_exons_total,
                    "n_exons_metric": result.n_exons_metric[metric],
                }
            )
    return rows


def _paired_frame(
    frame_a: pl.DataFrame,
    frame_b: pl.DataFrame,
) -> pl.DataFrame:
    """Inner-join two models to their shared variants."""

    shared_columns = ["variant_key", "exon_key", "delta_psi_pct", "sdv"]
    left = frame_a.select(*shared_columns, pl.col("score").alias("score_a"))
    right = frame_b.select("variant_key", pl.col("score").alias("score_b"))
    return left.join(right, on="variant_key", how="inner").drop_nulls()


def _delta_rows(
    joined: pl.DataFrame,
    dataset: str,
    axis: str,
    n_bootstrap: int,
    seed: int,
    min_exon_variants: int,
    min_class_count: int,
) -> list[dict[str, object]]:
    """Calculate paired within-family ensemble deltas."""

    rows: list[dict[str, object]] = []
    ensembles = joined.filter(pl.col("is_ensemble"))
    for group in ensembles["group"].unique(maintain_order=True).to_list():
        group_frame = ensembles.filter(pl.col("group") == group)
        for family in group_frame["family"].unique(maintain_order=True).to_list():
            family_frame = group_frame.filter(pl.col("family") == family)
            for reference_arm, comparison_arm in ARM_PAIRS:
                reference_models = family_frame.filter(pl.col("arm") == reference_arm)[
                    "model"
                ].unique().to_list()
                comparison_models = (
                    family_frame.filter(pl.col("arm") == comparison_arm)["model"]
                    .unique()
                    .to_list()
                )
                for reference_model in reference_models:
                    for comparison_model in comparison_models:
                        frame_a = family_frame.filter(
                            pl.col("model") == reference_model
                        )
                        frame_b = family_frame.filter(
                            pl.col("model") == comparison_model
                        )
                        paired = _paired_frame(frame_a, frame_b)
                        if paired.is_empty():
                            continue
                        direction_a = str(_one_value(frame_a, "score_direction"))
                        direction_b = str(_one_value(frame_b, "score_direction"))
                        score_a = paired["score_a"].cast(pl.Float64).to_numpy()
                        score_b = paired["score_b"].cast(pl.Float64).to_numpy()
                        delta = paired["delta_psi_pct"].cast(pl.Float64).to_numpy()
                        sdv = paired["sdv"].cast(pl.Boolean).to_numpy()
                        exons = paired["exon_key"].cast(pl.String).to_numpy()
                        inclusion_a, loss_a = orient_scores(score_a, direction_a)
                        inclusion_b, loss_b = orient_scores(score_b, direction_b)
                        result_a = calculate_metrics(
                            inclusion_a,
                            loss_a,
                            delta,
                            sdv,
                            exons,
                            min_exon_variants,
                            min_class_count,
                        )
                        result_b = calculate_metrics(
                            inclusion_b,
                            loss_b,
                            delta,
                            sdv,
                            exons,
                            min_exon_variants,
                            min_class_count,
                        )
                        _, exon_codes = _encode_exons(exons)
                        n_exons = result_a.n_exons_total
                        exon_rho_a = _exon_correlations(
                            inclusion_a,
                            delta,
                            exon_codes,
                            n_exons,
                            min_exon_variants,
                        )
                        exon_rho_b = _exon_correlations(
                            inclusion_b,
                            delta,
                            exon_codes,
                            n_exons,
                            min_exon_variants,
                        )
                        common_exons = np.isfinite(exon_rho_a) & np.isfinite(
                            exon_rho_b
                        )
                        result_a.values["median_exon_spearman"] = float(
                            np.median(exon_rho_a[common_exons])
                        ) if np.any(common_exons) else float("nan")
                        result_b.values["median_exon_spearman"] = float(
                            np.median(exon_rho_b[common_exons])
                        ) if np.any(common_exons) else float("nan")
                        result_a.n_exons_metric["median_exon_spearman"] = int(
                            common_exons.sum()
                        )
                        result_b.n_exons_metric["median_exon_spearman"] = int(
                            common_exons.sum()
                        )
                        intervals = bootstrap_deltas(
                            score_a,
                            direction_a,
                            score_b,
                            direction_b,
                            delta,
                            sdv,
                            exons,
                            min_exon_variants,
                            min_class_count,
                            n_bootstrap,
                            _bootstrap_seed(
                                seed,
                                dataset,
                                axis,
                                str(group),
                                str(reference_model),
                                str(comparison_model),
                            ),
                        )
                        n = paired.height
                        n_pos = int(sdv.sum())
                        n_neg = n - n_pos
                        for metric in METRICS:
                            rows.append(
                                {
                                    "dataset": dataset,
                                    "axis": axis,
                                    "group": str(group),
                                    "family": str(family),
                                    "metric": metric,
                                    "reference_model": str(reference_model),
                                    "reference_arm": reference_arm,
                                    "comparison_model": str(comparison_model),
                                    "comparison_arm": comparison_arm,
                                    "delta": (
                                        result_b.values[metric]
                                        - result_a.values[metric]
                                    ),
                                    "ci_low": intervals[metric][0],
                                    "ci_high": intervals[metric][1],
                                    "n": n,
                                    "n_pos": n_pos,
                                    "n_neg": n_neg,
                                    "prevalence": n_pos / n,
                                    "n_exons_total": result_a.n_exons_total,
                                    "n_exons_metric": min(
                                        result_a.n_exons_metric[metric],
                                        result_b.n_exons_metric[metric],
                                    ),
                                }
                            )
    return rows


def _write_tsv(
    rows: Iterable[dict[str, object]],
    path: Path,
    columns: tuple[str, ...],
) -> None:
    """Write records as a tab-separated table, including an empty schema."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if rows:
        pl.DataFrame(rows).select(columns).write_csv(path, separator="\t")
    else:
        pl.DataFrame({column: [] for column in columns}).write_csv(
            path,
            separator="\t",
        )


def main(argv: list[str] | None = None) -> int:
    """Run grouped metric estimation."""

    args = parse_args(argv)
    configure_logging(args.output_metrics)
    start = time.monotonic()
    LOGGER.info("Command: %s", shlex.join(sys.argv if argv is None else [*argv]))
    LOGGER.info("Working directory: %s", os.getcwd())
    joined = _prepare_input(args.grouped_variants, args.predictions, args.axis)
    LOGGER.info(
        "Joined %s prediction rows across %s models",
        f"{joined.height:,}",
        joined["model"].n_unique(),
    )
    metric_rows = _metric_rows(
        joined,
        args.dataset,
        args.axis,
        args.n_bootstrap,
        args.seed,
        args.min_exon_variants,
        args.min_class_count,
    )
    delta_rows = _delta_rows(
        joined,
        args.dataset,
        args.axis,
        args.n_bootstrap,
        args.seed,
        args.min_exon_variants,
        args.min_class_count,
    )
    _write_tsv(metric_rows, args.output_metrics, METRIC_COLUMNS)
    _write_tsv(delta_rows, args.output_deltas, DELTA_COLUMNS)
    LOGGER.info(
        "Wrote %d metric rows to %s and %d delta rows to %s",
        len(metric_rows),
        args.output_metrics,
        len(delta_rows),
        args.output_deltas,
    )
    LOGGER.info("Run time: %.2f seconds", time.monotonic() - start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
