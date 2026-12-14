"""Reusable ranking metrics for splice-site (and general binary) evaluation.

Exposes :func:`topk_accuracy` (the canonical importable copy of the top-(m x L)
accuracy metric also documented in the
``loris_evaluate_splice_site_prediction`` skill) and :func:`approximate_ap`
(a fast large-N ranking surrogate for auPRC). These two are pure NumPy -- no
dependency beyond ``numpy``.

:func:`site_consistency_loss` (view-consistency de-biasing),
:func:`deletion_order_loss` (short-vs-long deletion ordering hinge) and
:func:`site_anchor_kl_loss` (KL proximity to a frozen baseline) are small **Torch**
training losses; they lazily import ``torch`` inside the function so that importing
this module for the numpy-only ranking metrics stays torch-free.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:                                   # torch is a lazy, function-local import
    import torch


def topk_accuracy(
    labels: np.ndarray,
    scores: np.ndarray,
    k_multipliers: Sequence[float] = (1.0,),
) -> dict[float, float]:
    """Top-(m x L) accuracy for each multiplier ``m``, where ``L = n_pos``.

    For each multiplier ``m``, set ``k = round(m * n_pos)``, rank all ``N``
    positions by ``scores`` descending (stable sort), take the top ``k`` and report
    the fraction that are truly positive. At ``m = 1.0`` (``k = n_pos``) this is the
    "top-1L accuracy" and precision == recall by construction.

    Parameters
    ----------
    labels : np.ndarray
        Binary labels, shape ``(N,)``; 1 = true site of this class.
    scores : np.ndarray
        Predicted scores for this class, shape ``(N,)``. Any monotonic score
        (probability or logit) works -- only the ranking matters.
    k_multipliers : sequence of float, optional
        Multipliers ``m`` of ``n_pos`` defining ``k``. Default ``(1.0,)`` -> top-1L
        only.

    Returns
    -------
    dict[float, float]
        ``{m: accuracy}``. Every value is ``nan`` when the class is degenerate
        (``n_pos == 0`` or ``n_pos == N``), since top-k is then undefined.

    Notes
    -----
    Tie handling is deterministic but arbitrary: ``np.argsort(-scores,
    kind="stable")`` keeps the original position order among equal scores, and
    exactly the first ``k`` are taken. With heavy ties near the cutoff the reported
    accuracy depends on that arbitrary-but-reproducible order.
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    n_total = int(labels.size)
    n_pos = int(labels.sum())
    if not 0 < n_pos < n_total:
        return {float(m): float("nan") for m in k_multipliers}
    ranked = labels[np.argsort(-scores, kind="stable")]
    out: dict[float, float] = {}
    for m in k_multipliers:
        k = int(round(m * n_pos))
        k = max(1, min(k, n_total))
        out[float(m)] = float(ranked[:k].sum() / k)
    return out


def approximate_ap(
    labels: np.ndarray,
    scores: np.ndarray,
    k_multipliers: Sequence[float] = (0.1, 0.5, 1.0),
) -> float:
    """Fast large-N approximation of average precision (mean top-(m x L) accuracy).

    Ranking surrogate for :func:`sklearn.metrics.average_precision_score`: the mean
    of the top-(m x L) accuracies over ``k_multipliers`` (``L = n_pos``). It ranks
    models essentially identically to true AP (validated Spearman ~ 1.0) but is
    **not** value-equal to it -- report it under its own name, never as "AP".

    With the default multipliers (all ``m <= 1.0``) it shares AP's endpoints: a
    perfect ranker (every positive above every negative) scores ``1.0`` and a random
    ranker scores the prevalence ``n_pos / N``.

    The speed at genome scale comes from the algorithm, not the metric: a single
    ``O(N)`` :func:`numpy.argpartition` selects the ``k_max = round(max(m) * n_pos)``
    highest scores, then only that sparse top slice is sorted (cheap because
    ``n_pos << N``). This avoids the full ``O(N log N)`` argsort and the several
    full-length precision/recall arrays that ``average_precision_score`` builds.

    Parameters
    ----------
    labels : np.ndarray
        Binary labels, shape ``(N,)``; 1 = true site of this class.
    scores : np.ndarray
        Predicted scores, shape ``(N,)``. Any monotonic score works -- only the
        ranking matters.
    k_multipliers : sequence of float, optional
        Multipliers ``m`` of ``n_pos`` defining each cutoff ``k = round(m * n_pos)``.
        Default ``(0.1, 0.5, 1.0)`` -- all ``<= 1.0`` so the endpoints above hold.

    Returns
    -------
    float
        Mean top-(m x L) accuracy, or ``nan`` when the class is degenerate
        (``n_pos == 0`` or ``n_pos == N``), since top-k is then undefined.

    Notes
    -----
    Equivalent to ``mean(topk_accuracy(labels, scores, k_multipliers).values())``.
    For continuous (distinct) scores the fast partition path is bit-identical to
    that full-sort reference. Under **heavy ties near a cutoff** the two can differ
    slightly: ``argpartition`` breaks boundary ties arbitrarily, whereas
    :func:`topk_accuracy`'s stable sort takes the first ``k`` in original order. This
    is a non-issue for continuous model scores.
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    n_total = int(labels.size)
    n_pos = int(labels.sum())
    if not 0 < n_pos < n_total:
        return float("nan")
    kmax = max(1, min(int(round(max(k_multipliers) * n_pos)), n_total))
    part = np.argpartition(scores, n_total - kmax)[n_total - kmax:]   # O(N) selection
    ranked = labels[part][np.argsort(-scores[part], kind="stable")]   # sort only kmax elems
    accs = []
    for m in k_multipliers:
        k = max(1, min(int(round(m * n_pos)), n_total))               # k <= kmax always
        accs.append(ranked[:k].sum() / k)
    return float(np.mean(accs))


def site_consistency_loss(
    logits_a: "torch.Tensor",
    logits_b: "torch.Tensor",
    metric: str = "symkl",
    *,
    eps: float = 1e-8,
    donor_index: int = 1,
    acceptor_index: int = 2,
) -> "torch.Tensor":
    r"""Output-consistency loss between two views' site logits (codon-frame invariance).

    Given the splice logits of the **same** sites under two exon-body shuffle views
    (in-frame vs off-frame -- byte-identical base composition and per-base register, differing
    *only* in codon order / frame), this penalizes any disagreement between their predicted
    site distributions. Minimizing it pushes the model's splice call to be **invariant to
    codon frame** while the main cross-entropy on the real sequence keeps exonic motifs (ESEs)
    usable. For ``symkl`` / ``js`` / ``mse`` both views keep gradient (the loss is symmetric:
    each view is pulled toward the other); the ``*_sg`` metrics pull view ``a`` toward a
    detached view-``b`` target.

    Numerically stable via ``log_softmax``; the site logits are up-cast to ``float32`` before
    the softmax so the loss is well-behaved under bf16/fp16 autocast.

    Parameters
    ----------
    logits_a, logits_b : torch.Tensor
        Site logits ``(N_sites, C)`` for the two views (rows aligned site-for-site), gathered
        at the same ``site_mask`` positions. ``C`` is the number of splice classes
        (``{none, donor, acceptor}`` -> ``C == 3``).
    metric : {"symkl", "js", "mse", "kl_sg", "mse3_sg"}, default "symkl"
        Divergence used. ``symkl`` = symmetric KL ``0.5*(KL(p_a||p_b) + KL(p_b||p_a))`` over
        the full ``C``-class softmax; ``js`` = Jensen-Shannon; ``mse`` = squared error on the
        donor/acceptor probability channels only (ignores the ``none`` channel).
        **Asymmetric stop-gradient** variants (view ``b`` is a detached target, only view ``a``
        receives gradient): ``kl_sg`` = ``KL(sg(p_b) || p_a)`` over the full softmax;
        ``mse3_sg`` = squared error ``(p_a - sg(p_b))^2`` over all ``C`` channels.
    eps : float, default 1e-8
        Stabilizer added inside the mixture log for ``js``.
    donor_index, acceptor_index : int, default 1, 2
        Class indices of the donor / acceptor channels (SpliceAI convention
        ``{0: none, 1: donor, 2: acceptor}``), used only by ``metric="mse"``.

    Returns
    -------
    torch.Tensor
        Scalar loss, mean over sites. ``0`` (differentiable) when ``N_sites == 0`` so the
        caller can add it unconditionally when a batch has no adversary/consistency site.
    """
    import torch.nn.functional as F  # lazy: keeps module import torch-free (see module docstring)

    if metric not in ("symkl", "js", "mse", "kl_sg", "mse3_sg"):
        raise ValueError(
            f"unknown metric {metric!r} (want 'symkl', 'js', 'mse', 'kl_sg', or 'mse3_sg')"
        )
    if logits_a.shape != logits_b.shape:
        raise ValueError(
            f"logits shape mismatch: {tuple(logits_a.shape)} vs {tuple(logits_b.shape)}"
        )
    if logits_a.shape[0] == 0:                       # no sites -> differentiable zero
        return (logits_a.sum() + logits_b.sum()) * 0.0

    a = logits_a.float()
    b = logits_b.float()
    if metric == "mse":
        pa = a.softmax(dim=-1)[..., [donor_index, acceptor_index]]
        pb = b.softmax(dim=-1)[..., [donor_index, acceptor_index]]
        return F.mse_loss(pa, pb)
    if metric == "mse3_sg":
        return F.mse_loss(a.softmax(dim=-1), b.detach().softmax(dim=-1))

    log_pa = F.log_softmax(a, dim=-1)
    log_pb = F.log_softmax(b, dim=-1)
    if metric == "kl_sg":
        log_pb = log_pb.detach()
        return (log_pb.exp() * (log_pb - log_pa)).sum(dim=-1).mean()
    pa = log_pa.exp()
    pb = log_pb.exp()
    if metric == "symkl":
        kl_ab = (pa * (log_pa - log_pb)).sum(dim=-1)
        kl_ba = (pb * (log_pb - log_pa)).sum(dim=-1)
        return (0.5 * (kl_ab + kl_ba)).mean()
    # metric == "js"
    m = 0.5 * (pa + pb)
    log_m = (m + eps).log()
    kl_am = (pa * (log_pa - log_m)).sum(dim=-1)
    kl_bm = (pb * (log_pb - log_m)).sum(dim=-1)
    return (0.5 * (kl_am + kl_bm)).mean()


def deletion_order_loss(
    p_ref: "torch.Tensor",
    p_short: "torch.Tensor",
    p_long: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    r"""One-sided ordering hinge: a shorter deletion must not have more impact than a longer one.

    For each deletion pair at one exon-body position, the impact of deletion ``k`` is
    ``I_k = |p_k[acc] - p_ref[acc]| + |p_k[don] - p_ref[don]|`` on the true-class probabilities
    at the exon's own acceptor and donor (the donor read at its shifted ALT index). The loss is
    ``mean(max(0, I_short - I_long))``; gradient flows through all three inputs (REF, short and
    long). Computed in ``float32``.

    Parameters
    ----------
    p_ref, p_short, p_long : torch.Tensor
        ``(N, 2)`` true-class probabilities ``(acceptor, donor)`` of the REF sequence and the
        short / long deletion, rows aligned pair-for-pair.

    Returns
    -------
    loss : torch.Tensor
        Scalar hinge, mean over pairs; a differentiable ``0`` when ``N == 0``.
    violation_rate : torch.Tensor
        Detached fraction of pairs with ``I_short > I_long`` (``nan`` when ``N == 0``).
    """
    import torch  # lazy: keeps module import torch-free (see module docstring)

    if not p_ref.shape == p_short.shape == p_long.shape or p_ref.ndim != 2:
        raise ValueError(f"expected matching (N, 2) inputs, got {tuple(p_ref.shape)}, "
                         f"{tuple(p_short.shape)}, {tuple(p_long.shape)}")
    if p_ref.shape[0] == 0:                          # no pairs -> differentiable zero
        zero = (p_ref.sum() + p_short.sum() + p_long.sum()) * 0.0
        return zero, torch.tensor(float("nan"), device=p_ref.device)
    ref = p_ref.float()
    i_short = (p_short.float() - ref).abs().sum(dim=-1)
    i_long = (p_long.float() - ref).abs().sum(dim=-1)
    gap = i_short - i_long
    return torch.relu(gap).mean(), (gap > 0).float().mean().detach()


def site_kl_impact(logits_ref: "torch.Tensor", logits_alt: "torch.Tensor") -> "torch.Tensor":
    r"""Per-pair deletion impact ``sum_site KL(P_ref.detach() || P_alt)`` over the full-class softmax.

    Parameters
    ----------
    logits_ref, logits_alt : torch.Tensor
        ``(N, S, C)`` site logits (``S`` sites per pair, e.g. acceptor + donor) of the REF sequence
        and of one deletion, rows aligned pair-for-pair. REF is detached (a fixed target); both are
        up-cast to ``float32`` before the ``log_softmax``.

    Returns
    -------
    torch.Tensor
        ``(N,)`` KL summed over the ``S`` sites; gradient flows into ``logits_alt`` only.
    """
    import torch.nn.functional as F  # lazy: keeps module import torch-free (see module docstring)

    log_p_ref = F.log_softmax(logits_ref.detach().float(), dim=-1)
    log_p_alt = F.log_softmax(logits_alt.float(), dim=-1)
    return (log_p_ref.exp() * (log_p_ref - log_p_alt)).sum(dim=(-1, -2))


def deletion_order_kl_loss(
    logits_ref: "torch.Tensor",
    logits_small: "torch.Tensor",
    logits_large: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    r"""KL ordering hinge: a smaller deletion must not move the site distribution more than a larger one.

    con005 variant of :func:`deletion_order_loss`. The impact of deletion ``k`` is
    ``kl_k = sum_{site in {acc, don}} KL(P_ref.detach() || P_k)`` (:func:`site_kl_impact`) on the
    3-class softmax at the exon's acceptor and donor (the donor read at its shifted ALT index). The
    loss is ``mean(max(0, kl_small - kl_large))``. REF is a detached target, so the hinge's gradient
    flows into the small and large deletions only (REF learns from the splice loss alone).

    Parameters
    ----------
    logits_ref, logits_small, logits_large : torch.Tensor
        ``(N, 2, C)`` site logits ``(acceptor, donor)`` of the REF sequence and the small / large
        deletion, rows aligned pair-for-pair.

    Returns
    -------
    loss : torch.Tensor
        Scalar hinge, mean over pairs; a differentiable ``0`` when ``N == 0``.
    violation_rate : torch.Tensor
        Detached fraction of pairs with ``kl_small > kl_large`` (``nan`` when ``N == 0``).
    """
    import torch  # lazy: keeps module import torch-free (see module docstring)

    if not logits_ref.shape == logits_small.shape == logits_large.shape or logits_ref.ndim != 3:
        raise ValueError(f"expected matching (N, 2, C) inputs, got {tuple(logits_ref.shape)}, "
                         f"{tuple(logits_small.shape)}, {tuple(logits_large.shape)}")
    if logits_ref.shape[0] == 0:                     # no pairs -> differentiable zero
        zero = (logits_ref.sum() + logits_small.sum() + logits_large.sum()) * 0.0
        return zero, torch.tensor(float("nan"), device=logits_ref.device)
    gap = site_kl_impact(logits_ref, logits_small) - site_kl_impact(logits_ref, logits_large)
    return torch.relu(gap).mean(), (gap > 0).float().mean().detach()


def site_anchor_kl_loss(
    logits_current: "torch.Tensor",
    logits_baseline: "torch.Tensor",
    *,
    eps: float = 1e-8,
) -> "torch.Tensor":
    r"""KL proximity anchor pulling current site probabilities toward a frozen baseline.

    Knowledge-distillation-style preservation term ``KL(P_baseline || P_current)`` over the
    full-class softmax at the gathered site positions, with the **baseline detached** (it is a
    fixed target and contributes no gradient). Added alongside the main splice cross-entropy, it
    keeps a de-biasing run's site probabilities close to a known-good frozen model -- preserving
    the calibrated donor/acceptor probabilities that downstream variant-effect (delta-PSI) scoring
    reads -- while a consistency term still pushes the splice call toward codon-frame invariance.
    Only the current view keeps gradient (asymmetric on purpose: current is pulled toward the
    fixed baseline, not the reverse).

    Numerically stable via ``log_softmax``; both logit tensors are up-cast to ``float32`` before
    the softmax so the loss is well-behaved under bf16/fp16 autocast.

    Parameters
    ----------
    logits_current : torch.Tensor
        Site logits ``(N_sites, C)`` from the **current** (training) model, gathered at the site
        positions (rows aligned site-for-site with ``logits_baseline``). Carries gradient.
    logits_baseline : torch.Tensor
        Site logits ``(N_sites, C)`` from the **frozen** baseline at the same positions. Detached
        internally, so it is a fixed target regardless of whether the caller passed grad through.
    eps : float, default 1e-8
        Signature-parity placeholder with :func:`site_consistency_loss` (the ``log_softmax``
        formulation needs no stabilizer); accepted so callers can pass it uniformly.

    Returns
    -------
    torch.Tensor
        Scalar loss, mean over sites. ``0`` (differentiable) when ``N_sites == 0`` so the caller
        can add it unconditionally when a batch has no site.
    """
    import torch.nn.functional as F  # lazy: keeps module import torch-free (see module docstring)

    if logits_current.shape != logits_baseline.shape:
        raise ValueError(
            f"logits shape mismatch: {tuple(logits_current.shape)} vs {tuple(logits_baseline.shape)}"
        )
    if logits_current.shape[0] == 0:                 # no sites -> differentiable zero
        return (logits_current.sum() + logits_baseline.sum()) * 0.0

    log_p_cur = F.log_softmax(logits_current.float(), dim=-1)
    log_p_base = F.log_softmax(logits_baseline.detach().float(), dim=-1)
    p_base = log_p_base.exp()
    kl = (p_base * (log_p_base - log_p_cur)).sum(dim=-1)   # KL(P_baseline || P_current) per site
    return kl.mean()
