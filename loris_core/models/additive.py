#!/usr/bin/env python3
r"""Additive splice model for attribution: periodic expert + per-scale SpliceAI residuals.

The logit is an explicit sum of interpretable components (per class)::

    z(i) = z_per(i) + z_1(i) + z_2(i) + z_3(i) + z_4(i)

* :class:`PeriodicExpert` (``z_per``) -- a frame-invariant coding-periodicity model that
  cannot learn local motifs by construction: fixed codon one-hots, phase-tied uniform
  pooling (dilation 3) on each side of a masked core, a phase contrast that removes
  composition, a linear codon score shared across phases, ``logsumexp`` over phases,
  then a tiny per-position MLP. A few k parameters.
* :class:`AdditiveSpliceAI` -- vanilla SpliceAI is already additive over its dense-skip
  groups: ``logits = W (skip(x) + sum_g conv_g(x_g)) + b``. So ``z_g = W conv_g(x_g)``
  (``skip`` + ``b`` folded into ``z_1``) needs no new architecture; the wrapper only
  exposes the per-group logits (RF 80 / 400 / 2k / 10k for the 10k stack), their prefix
  sums (for deep supervision) and, optionally, a frozen ``z_per``.

Because the logits are additive, the exact Shapley value of any ref->alt effect over the
components needs only one ref + one alt forward: every "these components at alt, the rest
at ref" coalition is a softmax of a sum (:func:`coalition_logits`, :func:`exact_shapley`).

Class order ``{0: none, 1: donor, 2: acceptor}`` (loris_core convention). Input ``(B, 4, L)``
one-hot A/C/G/T (N = all-zero), output ``(B, W, C)``, ``W = L - 2 * flanking_size``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from loris_core.models.spliceai import SpliceAI, SpliceAIOutput


# --------------------------------------------------------------------------- #
# periodic expert
# --------------------------------------------------------------------------- #
@dataclass
class PeriodicExpertConfig:
    """:class:`PeriodicExpert` configuration (also the checkpoint-rebuild kwargs).

    Parameters
    ----------
    core : int, default 10
        Core mask half-width ``c``: position ``i`` never reads ``[i - c + 1, i + c - 1]``
        (the nearest upstream codon ends at ``i - c``, the nearest downstream one starts
        at ``i + c``), which keeps the GT / AG consensus out.
    scales : tuple of int, default (10, 33, 100)
        Codons pooled per side and phase (30 / 99 / 300 nt).
    n_filters : int, default 4
        Linear codon scores per (side, scale), shared across the 3 phases.
    hidden_size : int, default 16
        Width of the per-position readout MLP.
    num_classes : int, default 3
        Output classes (none / donor / acceptor).
    flanking_size : int, default 5000
        Positions cropped per side (must match the trunk it is paired with).
    """

    core: int = 10
    scales: tuple[int, ...] = (10, 33, 100)
    n_filters: int = 4
    hidden_size: int = 16
    num_classes: int = 3
    flanking_size: int = 5000

    def __post_init__(self) -> None:
        self.scales = tuple(self.scales)   # JSON round-trips turn tuples into lists


def codon_onehot(x: torch.Tensor) -> torch.Tensor:
    """Trinucleotide one-hot at each start position: ``(B, 4, L)`` -> ``(B, 64, L)``.

    Channel ``16 a + 4 b + c`` of position ``p`` is ``x[a, p] x[b, p+1] x[c, p+2]``
    (A/C/G/T = 0..3), so a codon touching an N (all-zero column) or running past the end
    (the last 2 positions) is all-zero. Differentiable in ``x``.
    """
    b, _, length = x.shape
    d = torch.einsum("bil,bjl,bkl->bijkl", x[:, :, :-2], x[:, :, 1:-1], x[:, :, 2:])
    return F.pad(d.reshape(b, 64, length - 2), (0, 2))


class PeriodicExpert(nn.Module):
    """Frame-invariant coding-periodicity expert ``z_per`` (no motif capacity by design).

    For side ``s`` (upstream / downstream), phase ``phi`` and scale ``m``, the pooled codon
    profile at position ``i`` is the uniform mean of the codon one-hots ending at
    ``i - c - phi - 3t`` (upstream) or starting at ``i + c + phi + 3t`` (downstream),
    ``t < m``. Each (side, scale) projects it onto ``n_filters`` linear codon scores
    shared across phases; subtracting the phase mean (the phase contrast) removes
    composition, so a frame-free sequence scores 0 in expectation; ``logsumexp`` over the
    phases makes the readout invariant to which phase carries the signal. The
    ``2 * len(scales) * n_filters`` scores go through a 2-layer 1x1-conv MLP to the logits.
    Everything is linear up to the ``logsumexp``, so the projection is applied before the
    pooling (same result, 64 / n_filters x less work). Runs in fp32 (autocast disabled).
    """

    def __init__(self, config: PeriodicExpertConfig):
        super().__init__()
        self.config = config
        self.flanking_size = config.flanking_size
        n_tracks = 2 * len(config.scales) * config.n_filters
        self.codon_score = nn.Conv1d(64, n_tracks, 1, bias=False)   # bias cancels in the contrast
        self.readout = nn.Sequential(
            nn.Conv1d(n_tracks, config.hidden_size, 1),
            nn.ReLU(),
            nn.Conv1d(config.hidden_size, config.num_classes, 1),
        )

    def phase_scores(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Phase-contrast codon scores, ``(B, 2, n_scales, n_filters, 3, W)``.

        Axis 1 = side (0 upstream, 1 downstream), axis 4 = phase; sums to 0 over phases.
        """
        cfg = self.config
        c, f, nf = cfg.core, self.flanking_size, cfg.n_filters
        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            x = input_ids.float()
            b, _, length = x.shape
            w = length - 2 * f
            pad = c + 3 * max(cfg.scales) + 6           # keeps every slice below in range
            r = F.pad(self.codon_score(codon_onehot(x)), (pad, pad))   # (B, 2*S*F, L + 2 pad)
            r = r.view(b, 2, len(cfg.scales), nf, -1)
            sides = []
            for side in (0, 1):
                per_scale = []
                for si, m in enumerate(cfg.scales):
                    box = torch.full((nf, 1, m), 1.0 / m, device=x.device)
                    # pooled[j] = mean_{t<m} r[j + 3t]  (codon starts j, j+3, ..., j+3(m-1))
                    pooled = F.conv1d(r[:, side, si], box, dilation=3, groups=nf)
                    phases = []
                    for phi in range(3):
                        if side == 0:   # codons ending at i-c-phi-3t: lowest start i-c-phi-2-3(m-1)
                            start = f - c - phi - 2 - 3 * (m - 1) + pad
                        else:           # codons starting at i+c+phi+3t
                            start = f + c + phi + pad
                        phases.append(pooled[:, :, start:start + w])
                    per_scale.append(torch.stack(phases, dim=2))        # (B, F, 3, W)
                sides.append(torch.stack(per_scale, dim=1))             # (B, S, F, 3, W)
            u = torch.stack(sides, dim=1)                                # (B, 2, S, F, 3, W)
            return u - u.mean(dim=4, keepdim=True)

    def forward(self, input_ids: torch.Tensor) -> SpliceAIOutput:
        """``(B, 4, L)`` one-hot -> logits ``(B, W, C)`` over the central window."""
        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            s = torch.logsumexp(self.phase_scores(input_ids), dim=4)    # (B, 2, S, F, W)
            logits = self.readout(s.flatten(1, 3))                      # (B, C, W)
        return SpliceAIOutput(logits=logits.permute(0, 2, 1).contiguous())

    # ---- checkpoint glue (used by loris_core.train.checkpoint) ---------------
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this model (``asdict`` of the config)."""
        return asdict(self.config)

    @classmethod
    def from_config(cls, **config_kwargs: Any) -> "PeriodicExpert":
        """Rebuild a model from a flat config dict (checkpoint reconstruction)."""
        return cls(PeriodicExpertConfig(**config_kwargs))


# --------------------------------------------------------------------------- #
# additive SpliceAI
# --------------------------------------------------------------------------- #
@dataclass
class AdditiveOutput:
    """Forward output of :class:`AdditiveSpliceAI`.

    Attributes
    ----------
    logits : torch.Tensor
        ``(B, W, C)`` full-model logits (sum of all components) -- what eval tools read.
    components : torch.Tensor
        ``(B, W, K, C)`` per-component logits, order ``AdditiveSpliceAI.component_names``.
    prefix_logits : torch.Tensor
        ``(B, W, G, C)``: ``z_per + sum_{g <= k} z_g`` for trunk group ``k = 1..G``
        (``[..., -1, :] == logits``); the deep-supervision targets.
    group_hidden : torch.Tensor or None
        ``(B, G, H, W)`` cropped pre-head group contributions (``skip`` folded into group
        1), only with ``output_group_hidden=True`` (linear probes).
    """

    logits: torch.Tensor
    components: torch.Tensor
    prefix_logits: torch.Tensor
    group_hidden: torch.Tensor | None = None


def _rf_name(rf: int) -> str:
    """``10001 -> 'rf10k'``, ``401 -> 'rf400'`` (context nt = RF - 1)."""
    n = rf - 1
    return f"rf{n // 1000}k" if n >= 1000 and n % 1000 == 0 else f"rf{n}"


class AdditiveSpliceAI(nn.Module):
    """SpliceAI exposed as a sum of per-dense-skip-group logits (+ an optional ``z_per``).

    The trunk is a plain :class:`SpliceAI` (same parameters / state-dict keys under
    ``trunk.``); ``sum(components) == SpliceAI(x).logits`` for the same weights.

    Parameters
    ----------
    trunk : SpliceAI
        The residual dilated-CNN model whose dense-skip groups become ``z_1 .. z_G``.
    periodic : PeriodicExpert or None
        Optional periodic expert ``z_per`` (first component). Its ``flanking_size`` must
        match the trunk's.
    freeze_periodic : bool, default True
        Freeze ``periodic`` (``requires_grad=False``): stage 2 trains the trunk only.
    """

    def __init__(self, trunk: SpliceAI, periodic: PeriodicExpert | None = None,
                 freeze_periodic: bool = True):
        super().__init__()
        if periodic is not None and periodic.flanking_size != trunk.flanking_size:
            raise ValueError(f"periodic flanking_size {periodic.flanking_size} != "
                             f"trunk {trunk.flanking_size}")
        self.trunk = trunk
        self.periodic = periodic
        self.freeze_periodic = bool(freeze_periodic)
        self.flanking_size = trunk.flanking_size
        if periodic is not None and self.freeze_periodic:
            periodic.requires_grad_(False)
        # dense-skip taps after these 0-indexed blocks (same rule as _Encoder.forward)
        cfg = trunk.config
        n_blocks = len(cfg.kernel_size)
        self.group_ends = tuple(i for i in range(n_blocks) if (i + 1) % 4 == 0 or i + 1 == n_blocks)
        rf, self.receptive_fields = 1, []
        for i in range(n_blocks):
            rf += 2 * (cfg.kernel_size[i] - 1) * cfg.atrous_rate[i]   # two convs per ResBlock
            if i in self.group_ends:
                self.receptive_fields.append(rf)
        self.component_names = (("per",) if periodic is not None else ()) + tuple(
            _rf_name(r) for r in self.receptive_fields)

    def forward(self, input_ids: torch.Tensor, output_group_hidden: bool = False) -> AdditiveOutput:
        """``(B, 4, L)`` one-hot -> :class:`AdditiveOutput` over the central window."""
        trunk, enc = self.trunk, self.trunk.encoder
        x = trunk.embedding(input_ids)
        acc = enc.skip(x)
        groups: list[torch.Tensor] = []
        for i, block in enumerate(enc.resblocks):
            x = block(x)
            if i in self.group_ends:
                g = enc.convs[len(groups)](x)
                groups.append(acc + g if not groups else g)   # skip folded into group 1
        f = self.flanking_size
        if f > 0:
            groups = [g[:, :, f:-f] for g in groups]
        weight, bias = trunk.classifier.weight, trunk.classifier.bias
        z = torch.stack([F.conv1d(g, weight, bias if k == 0 else None)
                         for k, g in enumerate(groups)], dim=2)      # (B, C, G, W)
        z = z.permute(0, 3, 2, 1)                                     # (B, W, G, C)
        prefix = z.cumsum(dim=2)
        components = z
        if self.periodic is not None:
            zp = self.periodic(input_ids).logits[:, :, None].to(z.dtype)   # (B, W, 1, C)
            prefix = prefix + zp
            components = torch.cat([zp, z], dim=2)
        return AdditiveOutput(
            logits=prefix[:, :, -1],
            components=components,
            prefix_logits=prefix,
            group_hidden=torch.stack(groups, dim=1) if output_group_hidden else None,
        )

    # ---- checkpoint glue (used by loris_core.train.checkpoint) ---------------
    def config_dict(self) -> dict[str, Any]:
        """Return the kwargs that rebuild this wrapper (trunk + expert configs)."""
        return {
            "trunk_config": self.trunk.config_dict(),
            "periodic_config": None if self.periodic is None else self.periodic.config_dict(),
            "freeze_periodic": self.freeze_periodic,
        }

    @classmethod
    def from_config(cls, *, trunk_config: dict[str, Any],
                    periodic_config: dict[str, Any] | None = None,
                    freeze_periodic: bool = True) -> "AdditiveSpliceAI":
        """Rebuild a wrapper from a flat config dict (checkpoint reconstruction)."""
        periodic = None if periodic_config is None else PeriodicExpert.from_config(**periodic_config)
        return cls(SpliceAI.from_config(**trunk_config), periodic, freeze_periodic)


# --------------------------------------------------------------------------- #
# exact Shapley over additive components
# --------------------------------------------------------------------------- #
def coalition_logits(ref: torch.Tensor, alt: torch.Tensor) -> torch.Tensor:
    """Logits of every ref/alt coalition: ``(..., K, C)`` x2 -> ``(..., 2**K, C)``.

    Coalition ``s`` (bit ``k`` set = component ``k`` at alt, else at ref) gets
    ``sum_k ref_k + sum_{k in s} (alt_k - ref_k)``; ``s = 0`` is the ref sum,
    ``s = 2**K - 1`` the alt sum.
    """
    n = ref.shape[-2]
    bits = torch.arange(2 ** n, device=ref.device)[:, None] >> torch.arange(n, device=ref.device)
    masks = (bits & 1).to(ref.dtype)                                  # (2**K, K)
    return ref.sum(-2).unsqueeze(-2) + torch.einsum("sk,...kc->...sc", masks, alt - ref)


def exact_shapley(values: torch.Tensor) -> torch.Tensor:
    """Exact Shapley values from a full coalition table: ``(..., 2**K)`` -> ``(..., K)``.

    ``values[..., s]`` is the payoff of coalition bitmask ``s`` (bit ``k`` = player ``k``).
    ``phi_k = sum_{s not containing k} |s|! (K - |s| - 1)! / K! * (v(s | k) - v(s))``, so
    ``phi.sum(-1) == values[..., -1] - values[..., 0]`` (efficiency).
    """
    n_coal = values.shape[-1]
    n = n_coal.bit_length() - 1
    if 2 ** n != n_coal:
        raise ValueError(f"last axis must be 2**K, got {n_coal}")
    s = torch.arange(n_coal, device=values.device)
    size = torch.zeros_like(s)
    for k in range(n):
        size += (s >> k) & 1
    weight = torch.tensor([math.factorial(j) * math.factorial(n - j - 1) / math.factorial(n)
                           for j in range(n)], dtype=values.dtype, device=values.device)
    phi = []
    for k in range(n):
        without = s[((s >> k) & 1) == 0]
        gain = values[..., without | (1 << k)] - values[..., without]
        phi.append((gain * weight[size[without]]).sum(-1))
    return torch.stack(phi, dim=-1)
