"""Weighted ranking metrics and the paired variant bootstrap shared by 03_eval_phase2.py / 04_eval_phase1.py.

Bootstrap = integer weights per variant (multinomial resample counts); every row inherits its variant's weight, so a
metric on the weighted rows equals the metric on the resampled (duplicated) rows. Optional fixed row weights (e.g.
inverse sampling probabilities of a subsample) multiply the bootstrap counts. Scores are sorted once per task.
"""

import logging
import time
from typing import Callable

import numpy as np


class RankTask:
    """Rows of one binary ranking task, sorted once by score (descending) with distinct-score group ends.

    Parameters
    ----------
    score : np.ndarray
        Scores (higher = more positive); NaN rows must be removed beforehand.
    y : np.ndarray
        Binary labels.
    vidx : np.ndarray
        Variant index of each row (bootstrap unit).
    w : np.ndarray, optional
        Fixed row weights (default 1), multiplied by the bootstrap counts.
    """

    def __init__(self, score: np.ndarray, y: np.ndarray, vidx: np.ndarray, w: np.ndarray | None = None):
        o = np.argsort(-score, kind="mergesort")
        s = score[o]
        self.y = y[o].astype(np.float64)
        self.vidx = vidx[o]
        self.w = np.ones(len(s)) if w is None else np.asarray(w, np.float64)[o]
        self.last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
        self.n_pos = int(self.y.sum())
        self.n = len(s)

    def curves(self, counts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Cumulative weighted TP / FP at each distinct score threshold."""
        w = self.w if counts is None else self.w * counts[self.vidx]
        tp = np.cumsum(w * self.y)[self.last]
        fp = np.cumsum(w * (1.0 - self.y))[self.last]
        return tp, fp

    def ap(self, counts: np.ndarray | None = None) -> float:
        """Average precision (sklearn ``average_precision_score`` with sample weights)."""
        tp, fp = self.curves(counts)
        if tp[-1] <= 0:
            return float("nan")
        prec = tp / np.maximum(tp + fp, 1e-300)
        return float(np.sum(np.diff(np.r_[0.0, tp / tp[-1]]) * prec))

    def auroc(self, counts: np.ndarray | None = None) -> float:
        """Area under the ROC curve (trapezoid over distinct thresholds, ties = diagonal)."""
        tp, fp = self.curves(counts)
        if tp[-1] <= 0 or fp[-1] <= 0:
            return float("nan")
        tpr, fpr = np.r_[0.0, tp / tp[-1]], np.r_[0.0, fp / fp[-1]]
        return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def resample_counts(rng: np.random.Generator, n_var: int) -> np.ndarray:
    """Bootstrap counts per variant (n_var draws with replacement)."""
    return np.bincount(rng.integers(0, n_var, n_var), minlength=n_var)


def summarize_diff(point: float, boots: np.ndarray) -> dict[str, float]:
    """Point difference, 95% percentile CI and two-sided bootstrap p (sign flips around 0)."""
    b = boots[np.isfinite(boots)]
    if b.size == 0:
        return {"diff": point, "ci_lo": float("nan"), "ci_hi": float("nan"), "p_boot": float("nan"), "n_boot": 0}
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return {"diff": point, "ci_lo": float(np.percentile(b, 2.5)), "ci_hi": float(np.percentile(b, 97.5)),
            "p_boot": float(p), "n_boot": int(b.size)}


def weighted_rate(num: np.ndarray, den: np.ndarray, vidx: np.ndarray, counts: np.ndarray | None = None) -> float:
    """sum(w * num) / sum(w * den) over rows (num, den boolean), w = variant counts."""
    w = np.ones(len(vidx)) if counts is None else counts[vidx]
    d = (w * den).sum()
    return float((w * num).sum() / d) if d > 0 else float("nan")


def rate_at_sensitivity(pds: np.ndarray, val: np.ndarray, pvi: np.ndarray, tds: np.ndarray, tvi: np.ndarray,
                        cutoffs: np.ndarray, target: float) -> Callable[[np.ndarray | None], float]:
    """Validation rate at a matched sensitivity on the rate-vs-sensitivity curve, as f(variant counts).

    Per cutoff c: rate = weighted fraction validated among predictions with DS >= c, sensitivity = weighted fraction
    of truth rows with DS >= c (weights = bootstrap counts of their variants). Cutoffs without a (weighted)
    prediction are dropped; the rate is linearly interpolated at ``target`` over the points sorted by sensitivity
    (ties: higher cutoff first); NaN when ``target`` exceeds the maximum sensitivity.

    Parameters
    ----------
    pds, val, pvi : np.ndarray
        Predictions: DS, validated (bool), variant index.
    tds, tvi : np.ndarray
        Truth rows: the model's DS at the true site (-1 if not predicted there), variant index.
    cutoffs : np.ndarray
        DS cutoffs of the curve.
    target : float
        Sensitivity to match.
    """
    op, ot = np.argsort(-pds, kind="mergesort"), np.argsort(-tds, kind="mergesort")
    kp = np.searchsorted(-pds[op], -cutoffs, side="right")      # predictions with DS >= cutoff
    kt = np.searchsorted(-tds[ot], -cutoffs, side="right")
    val, pvi, tvi = val[op].astype(np.float64), pvi[op], tvi[ot]

    def f(counts: np.ndarray | None = None) -> float:
        wp = np.ones(len(pvi)) if counts is None else counts[pvi].astype(np.float64)
        wt = np.ones(len(tvi)) if counts is None else counts[tvi].astype(np.float64)
        n_t = wt.sum()
        cp = np.concatenate([[0.0], np.cumsum(wp)])[kp]
        ok = cp > 0
        if n_t <= 0 or not ok.any():
            return float("nan")
        cv = np.concatenate([[0.0], np.cumsum(wp * val)])[kp]
        se = np.concatenate([[0.0], np.cumsum(wt)])[kt][ok] / n_t
        if target > se.max():
            return float("nan")
        o = np.lexsort((-cutoffs[ok], se))
        return float(np.interp(target, se[o], (cv[ok] / cp[ok])[o]))
    return f


def null_percentile(score: np.ndarray, null_score: np.ndarray) -> np.ndarray:
    """Fraction of the null scores >= each score (the score's rank among the task's nulls; 0 = above every null).

    Parameters
    ----------
    score : np.ndarray
        Scores to rank (higher = more positive).
    null_score : np.ndarray
        Scores of the task's null rows (NaN removed beforehand).
    """
    s = np.sort(np.asarray(null_score, np.float64))
    return (len(s) - np.searchsorted(s, np.asarray(score, np.float64), side="left")) / len(s)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN entries kept, excluded from the family)."""
    p = np.asarray(p, np.float64)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    o = ok[np.argsort(p[ok], kind="mergesort")]
    m = len(o)
    out[o] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    return out


def paired_bootstrap(fns: dict[str, dict], keys: list, n_var: int, n_boot: int, seed: int = 0,
                     ref: str | None = None) -> list[dict]:
    """Paired variant bootstrap of k models' metrics (same resamples for all), reference model vs each other.

    Parameters
    ----------
    fns : dict
        {model: {key: f(counts or None) -> float}}, k >= 2 models.
    keys : list
        Metric keys present for every model.
    n_var : int
        Number of variants (bootstrap units).
    n_boot : int
        Resamples.
    seed : int
        RNG seed.
    ref : str, optional
        Reference model (default: the last one).

    Returns
    -------
    list of dict
        Per key: ``key``, each model's point value and 95% percentile CI (``{m}_ci_lo`` / ``{m}_ci_hi``), and
        :func:`summarize_diff` of ref - other. Two models: unsuffixed ``diff`` / ``ci_lo`` / ``ci_hi`` / ``p_boot`` /
        ``n_boot`` (the ssu012 layout); more: suffixed ``_{other}`` plus ``p_holm_{other}`` (Holm over the k - 1
        comparisons of each key).
    """
    ref = ref or list(fns)[-1]
    others = [m for m in fns if m != ref]
    point = {m: np.array([fns[m][k](None) for k in keys]) for m in fns}
    rng = np.random.default_rng(seed)
    bs = {m: np.empty((n_boot, len(keys))) for m in fns}
    t0 = time.time()
    for i in range(n_boot):
        c = resample_counts(rng, n_var)
        for m in fns:
            bs[m][i] = [fns[m][k](c) for k in keys]
        if i % 200 == 0:
            logging.info("bootstrap %d/%d (%.0f s)", i, n_boot, time.time() - t0)
    rows = []
    for j, k in enumerate(keys):
        row = {"key": k}
        for m in fns:
            col = bs[m][:, j]
            ok = np.isfinite(col)
            lo, hi = np.percentile(col[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
            row.update({m: point[m][j], f"{m}_ci_lo": float(lo), f"{m}_ci_hi": float(hi)})
        for o in others:
            d = summarize_diff(point[ref][j] - point[o][j], bs[ref][:, j] - bs[o][:, j])
            row.update(d if len(others) == 1 else {f"{c}_{o}": v for c, v in d.items()})
        if len(others) > 1:
            row.update({f"p_holm_{o}": float(q) for o, q in zip(others, holm([row[f"p_boot_{o}"] for o in others]))})
        rows.append(row)
    return rows
