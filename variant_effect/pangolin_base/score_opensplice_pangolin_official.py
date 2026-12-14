#!/usr/bin/env python3
"""Score the official Pangolin-v2 probability nets (12 single + ens12) on OpenSplice.

Deletion (or any-``--prepped``) counterpart of the existing OpenSplice SNV
Pangolin reference bundle
(``benchmarks/opensplice/predictions/pangolin_v2_prob.12single_ens12.wide.tsv.gz``),
in the *same* wide schema and sign convention so the two concatenate into one
unified table.

Design = ``scripts/opensplice_score.py`` (prepped-table reading, per-exon ref
caching, 5'-anchored indel alt, zero-insert deletion realignment) fused with
``scripts/score_vexseq_pangolin_official.py`` (12 v2 probability nets
``t{0..3}_r{1..3}`` loaded via ``importlib``, ``INDEX_MAP`` channels, wide schema).

Pangolin emits one splice track per head, so the same channel is read at both the
acceptor and donor site. Deletion realignment matches OpenSplice's own
``pangolin_genome_deletions_inference.py`` (zero-insert at the first deleted
base) -- but with **v2** weights (``final.{rep}.{head}.3.v2``), not the v1 weights
OpenSplice's ``pangolin_genome`` column used, so the deletion rows are on the same
footing as the v2 SNV bundle.

Per variant, per member:

* ``delta_donor    = P_ref(@ donor_site)    - P_alt(@ donor_site)``
* ``delta_acceptor = P_ref(@ acceptor_site) - P_alt(@ acceptor_site)``
* ``exon_site_score = delta_donor + delta_acceptor``   (positive = native-site loss)
* ``delta_max = |exon_site_score|`` and ``signed_loss = exon_site_score``
  (the proxy convention the OpenSplice SNV bundle uses for a single track).

``ens12`` = mean of the 12 nets' per-variant deltas.

Shard **by exon** (keeps ref caching intact) for a Slurm array. Output = one wide
``variant_id``-keyed TSV per shard: ``variant_id`` then ``<member>__<field>`` for
member in ``{t0_r1..t3_r3, ens12}`` x field in ``{delta_donor, delta_acceptor,
exon_site_score, delta_max, signed_loss}``.

Run (randi torch env) with ``PYTHONPATH=<this repository's root>`` (genome reader
``loris_core._io._genome.GenomeH5``) and ``--pangolin-dir`` / ``$PANGOLIN_ROOT`` = a Pangolin
repository checkout.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import torch

from loris_core._io._genome import GenomeH5  # release copy: the repository's genome reader

logger = logging.getLogger("score_opensplice_pangolin_official")

# Even (probability) head -> output channel (verbatim from Pangolin custom_usage.py).
INDEX_MAP = {0: 1, 2: 4, 4: 7, 6: 10}
TISSUES = ["heart", "liver", "brain", "testis"]  # tissue = head // 2
EXPECTED_CROP = 5000  # Pangolin trunk crop per side (CL // 2, CL = 10000)

#: per-member score fields (pins the wide-bundle schema; matches the SNV bundle).
SCORE_FIELDS = ("delta_donor", "delta_acceptor", "exon_site_score", "delta_max", "signed_loss")

#: Base -> integer code (N/A/C/G/T = 0/1/2/3/4), matching GenomeH5's encoding.
NT2INT = {"N": 0, "A": 1, "C": 2, "G": 3, "T": 4}
_ASCII2INT = np.zeros(256, dtype=np.int64)
for _nt, _i in NT2INT.items():
    _ASCII2INT[ord(_nt)] = _i
#: (5, 4) float32 one-hot lookup, ACGT order; code 0 (N) -> all-zero column.
ONEHOT = np.concatenate([np.zeros((1, 4), np.float32), np.eye(4, dtype=np.float32)])
#: RC on integer codes: N->N, A<->T, C<->G.
_RC = np.asarray([0, 4, 3, 2, 1], dtype=np.int8)


def _expand(path: str | os.PathLike) -> str:
    """Expand ``~`` and environment variables in a path string."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def _encode(allele: str) -> np.ndarray:
    """Encode a (possibly multi-base) forward-strand allele to int8 codes 0..4."""
    return _ASCII2INT[np.frombuffer(allele.encode("ascii"), dtype=np.uint8)].astype(np.int8)


def build_exon_window(
    chrom: str, exon_start: int, exon_end: int, strand: str,
    genome: GenomeH5, window: int, flanking: int,
) -> tuple[np.ndarray, int, int, int, int]:
    """Fetch the forward ref window and window-frame splice-site indices.

    See ``scripts/score_opensplice_spliceai_official.build_exon_window`` -- verbatim
    port of the geometry in ``scripts/opensplice_score.py`` so both scorers agree.
    """
    L = window + 2 * flanking
    mid = (exon_start + exon_end) // 2
    left = mid - L // 2
    right = left + L
    ref_fwd = genome.fetch(chrom, left, right).astype(np.int8)
    off = left + flanking
    acc = exon_start - off
    don = exon_end - off
    if strand == "-":
        acc, don = window - 1 - don, window - 1 - acc
    return np.ascontiguousarray(ref_fwd), acc, don, left, right


def read_realigned(track: np.ndarray, site: int, del_pos: int, del_len: int) -> float:
    """Read ``track`` at ``site`` after a virtual zero-insert of ``del_len`` at ``del_pos``.

    **Plus-strand / SNV read.** O(1) equivalent of inserting ``del_len`` zeros at
    ``del_pos`` then reading ``[site]``: inside the deleted span -> 0 (destroyed),
    past it (high index) -> ``track[site - del_len]``, before it -> unchanged.
    SNV/insertion (``del_len <= 0``) -> plain read.

    Valid for ``+`` strand because there the model frame == the forward-genome
    frame in which the alt is padded on the genomic-3' (high-index) side, so the
    shifted content lands on the high side of the cut. Minus strand mirrors this --
    use ``read_realigned_minus`` (the alt is RC'd, moving the pad to the low side).
    """
    if del_len <= 0 or site < del_pos:
        return float(track[site])
    if site < del_pos + del_len:
        return 0.0
    return float(track[site - del_len])


def read_realigned_minus(track: np.ndarray, site: int, del_pos: int, del_len: int) -> float:
    """Minus-strand mirror of :func:`read_realigned` (reflected zero-insert read).

    On ``-`` strand the alt is reverse-complemented before scoring, so the
    deletion pad sits on the model **low-index** (mRNA-5') side: the low side is
    shifted and the high side is unchanged -- the reflection of the plus-strand
    read. A site inside the deleted span still reads 0; a site past it (high index)
    is unchanged; a site before it (low index) reads ``track[site + del_len]``.
    SNV/insertion (``del_len <= 0``) is a plain read (identical to ``read_realigned``).
    """
    if del_len <= 0 or site >= del_pos + del_len:
        return float(track[site])
    if site >= del_pos:
        return 0.0
    return float(track[site + del_len])


def load_pangolin_module(pangolin_dir: str) -> ModuleType:
    """Import ``pangolin/model.py`` by file path (avoids vcf/gffutils/pyfastx deps)."""
    model_py = os.path.join(_expand(pangolin_dir), "pangolin", "model.py")
    if not os.path.isfile(model_py):
        raise FileNotFoundError(f"Pangolin model.py not found at {model_py}")
    spec = importlib.util.spec_from_file_location("pangolin_model", model_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not build import spec for {model_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_prob_specs() -> list[dict]:
    """Build the 12 v2 probability-net specs, ordered ``t0_r1, t0_r2, ... t3_r3``."""
    specs: list[dict] = []
    for head in (0, 2, 4, 6):  # even heads = probability nets
        for rep in (1, 2, 3):  # v2 has 3 replicates
            specs.append({
                "fname": f"final.{rep}.{head}.3.v2",
                "head": head,
                "rep": rep,
                "channel": INDEX_MAP[head],
                "tissue": TISSUES[head // 2],
                "member": f"t{head // 2}_r{rep}",
            })
    return specs


def load_nets(module: ModuleType, pangolin_dir: str, specs: list[dict], device: str) -> list[torch.nn.Module]:
    """Instantiate + load weights for every spec, in ``eval`` mode on ``device``."""
    models_dir = os.path.join(_expand(pangolin_dir), "pangolin", "models")
    nets: list[torch.nn.Module] = []
    for spec in specs:
        path = os.path.join(models_dir, spec["fname"])
        if not os.path.isfile(path):
            raise FileNotFoundError(f"weight file missing: {path}")
        net = module.Pangolin(module.L, module.W, module.AR)
        net.load_state_dict(torch.load(path, map_location=device))
        net.to(device).eval()
        nets.append(net)
    logger.info("loaded %d Pangolin v2 probability nets onto %s", len(nets), device)
    return nets


@torch.no_grad()
def forward_channel(net: torch.nn.Module, batch_codes: np.ndarray, channel: int, device: str) -> np.ndarray:
    """One-hot ``(B, L)`` int codes -> the net's probability channel ``(B, W)`` as float32."""
    onehot = ONEHOT[batch_codes]                                 # (B, L, 4)
    x = torch.from_numpy(onehot.transpose(0, 2, 1)).to(device).float()   # (B, 4, L)
    out = net(x)                                                # (B, 12, W)
    return out[:, channel, :].float().cpu().numpy().astype(np.float32)


def shard_exon_groups(group_keys: list, shard: int, num_shards: int) -> set[int]:
    """Return the set of exon-group indices assigned to ``shard`` (strided by exon)."""
    if not (0 <= shard < num_shards):
        raise ValueError(f"--shard {shard} out of range for --num-shards {num_shards}")
    return {i for i in range(len(group_keys)) if i % num_shards == shard}


def score(args: argparse.Namespace) -> None:
    """Score one exon-shard of the prepped OpenSplice table and write a wide TSV."""
    t0 = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("cwd=%s device=%s", os.getcwd(), device)

    module = load_pangolin_module(args.pangolin_dir)
    logger.info("Pangolin model.py: L=%d W=%s AR=%s", module.L,
                list(map(int, module.W)), list(map(int, module.AR)))
    specs = build_prob_specs()
    member_names = [s["member"] for s in specs]
    channels = [s["channel"] for s in specs]
    logger.info("pool: %d probability nets %s", len(specs), member_names)
    nets = load_nets(module, args.pangolin_dir, specs, device)

    W = args.window
    L = W + 2 * EXPECTED_CROP

    df = pl.read_csv(_expand(args.prepped), separator="\t")
    if args.limit:
        df = df.head(args.limit)
    df_idx = df.with_row_index("row_idx")
    exon_keys = ["chrom", "exon_start", "exon_end", "strand"]
    groups = list(df_idx.group_by(exon_keys, maintain_order=True))
    group_keys = [g[0] for g in groups]
    my_groups = shard_exon_groups(group_keys, args.shard, args.num_shards)
    n_my = sum(groups[i][1].height for i in my_groups)
    logger.info("prepped=%d rows, %d exons total -> shard %d/%d = %d exons, %d variants",
                df.height, len(groups), args.shard, args.num_shards, len(my_groups), n_my)

    # frame gate on net 0 over the first exon in this shard (cheap sanity check).
    if args.check and my_groups:
        gi0 = min(my_groups)
        (c0, s0, e0, st0), _ = groups[gi0]
        rf, ai, di, _l, _r = build_exon_window(str(c0), int(s0), int(e0), str(st0),
                                               GenomeH5(_expand(args.genome)), W, EXPECTED_CROP)
        rm = np.ascontiguousarray(_RC[rf[::-1]]) if str(st0) == "-" else rf
        tr = forward_channel(nets[0], rm[None, :], channels[0], device)[0]
        logger.info("frame-gate net0 P_ref donor@donor_site=%.4f acceptor@acceptor_site=%.4f",
                    float(tr[di]), float(tr[ai]))

    genome = GenomeH5(_expand(args.genome))

    n = df.height
    dd = {m: np.full(n, np.nan, np.float32) for m in member_names}   # delta_donor
    da = {m: np.full(n, np.nan, np.float32) for m in member_names}   # delta_acceptor
    keep_rows: list[int] = []
    variant_ids = df["variant_id"].to_list()

    buf_rows: list[int] = []
    buf_seqs: list[np.ndarray] = []
    buf_don: list[int] = []
    buf_acc: list[int] = []
    buf_delpos: list[int] = []
    buf_dellen: list[int] = []
    buf_strand: list[str] = []       # '+' / '-' picks the (plus vs mirrored) realign read
    ref_don = {m: {} for m in member_names}
    ref_acc = {m: {} for m in member_names}

    def flush() -> None:
        if not buf_seqs:
            return
        batch = np.stack(buf_seqs)
        tracks_by_member = [forward_channel(nets[mi], batch, channels[mi], device)
                            for mi in range(len(nets))]                # each (B, W)
        for k, ri in enumerate(buf_rows):
            dpos, dlen = buf_delpos[k], buf_dellen[k]
            don_i, acc_i = buf_don[k], buf_acc[k]
            # minus strand mirrors the deletion realignment; +/SNV keep the original read
            # (SNV output is identical either way -- del_len<=0 is a plain read in both).
            reader = read_realigned_minus if buf_strand[k] == "-" else read_realigned
            for mi, name in enumerate(member_names):
                tr = tracks_by_member[mi][k]                          # (W,)
                d_alt = reader(tr, don_i, dpos, dlen)
                a_alt = reader(tr, acc_i, dpos, dlen)
                dd[name][ri] = ref_don[name][ri] - d_alt
                da[name][ri] = ref_acc[name][ri] - a_alt
        buf_rows.clear(); buf_seqs.clear(); buf_don.clear(); buf_acc.clear()
        buf_delpos.clear(); buf_dellen.clear(); buf_strand.clear()

    n_exons = 0
    n_done = 0
    for gi in sorted(my_groups):
        (chrom, exon_start, exon_end, strand), grp = groups[gi]
        chrom, strand = str(chrom), str(strand)
        ref_fwd, acc_idx, don_idx, left, right = build_exon_window(
            chrom, int(exon_start), int(exon_end), strand, genome, W, EXPECTED_CROP)
        ref_model = np.ascontiguousarray(_RC[ref_fwd[::-1]]) if strand == "-" else ref_fwd
        ref_tracks = [forward_channel(nets[mi], ref_model[None, :], channels[mi], device)[0]
                      for mi in range(len(nets))]                     # each (W,)
        n_exons += 1

        for row in grp.iter_rows(named=True):
            ri = row["row_idx"]
            keep_rows.append(ri)
            for mi, name in enumerate(member_names):
                ref_don[name][ri] = float(ref_tracks[mi][don_idx])
                ref_acc[name][ri] = float(ref_tracks[mi][acc_idx])

            ref_enc = _encode(row["ref"])
            alt_enc = _encode(row["alt"])
            len_ref = len(ref_enc)
            del_len = int(row["del_len"])

            local = int(row["position"]) - left
            assert 0 <= local and local + len_ref <= L, \
                f"{row['variant_id']}: REF allele falls outside the fetched window"
            assert np.array_equal(ref_fwd[local:local + len_ref], ref_enc), (
                f"{row['variant_id']}: ref mismatch at forward window pos {local}")
            alt_fwd = np.concatenate([ref_fwd[:local], alt_enc, ref_fwd[local + len_ref:]])
            if len(alt_fwd) > L:
                alt_fwd = alt_fwd[:L]
            elif len(alt_fwd) < L:
                deficit = L - len(alt_fwd)
                extra = genome.fetch(chrom, right, right + deficit).astype(np.int8)
                alt_fwd = np.concatenate([alt_fwd, extra])
            alt_model = np.ascontiguousarray(_RC[alt_fwd[::-1]]) if strand == "-" else alt_fwd

            d0_fwd_win = (local + len(alt_enc)) - EXPECTED_CROP
            if del_len > 0:
                del_pos = (W - 1 - (d0_fwd_win + del_len - 1)) if strand == "-" else d0_fwd_win
            else:
                del_pos = 0

            buf_rows.append(ri); buf_seqs.append(alt_model)
            buf_don.append(don_idx); buf_acc.append(acc_idx)
            buf_delpos.append(del_pos); buf_dellen.append(del_len)
            buf_strand.append(strand)
            n_done += 1
            if len(buf_seqs) >= args.batch_size:
                flush()
        if n_exons % 50 == 0:
            logger.info("  %d exons, %d/%d variants (%.1fs)", n_exons, n_done, n_my, time.time() - t0)
    flush()
    genome.fp.close()

    keep_rows.sort()
    idx = np.asarray(keep_rows, dtype=np.int64)
    out: dict[str, object] = {"variant_id": [variant_ids[i] for i in keep_rows]}
    for name in member_names:
        delta_donor = dd[name][idx]
        delta_acceptor = da[name][idx]
        ess = delta_donor + delta_acceptor
        out[f"{name}__delta_donor"] = delta_donor
        out[f"{name}__delta_acceptor"] = delta_acceptor
        out[f"{name}__exon_site_score"] = ess
        out[f"{name}__delta_max"] = np.abs(ess)
        out[f"{name}__signed_loss"] = ess
    ens_dd = np.mean([dd[m][idx] for m in member_names], axis=0)
    ens_da = np.mean([da[m][idx] for m in member_names], axis=0)
    ens_ess = ens_dd + ens_da
    out["ens12__delta_donor"] = ens_dd
    out["ens12__delta_acceptor"] = ens_da
    out["ens12__exon_site_score"] = ens_ess
    out["ens12__delta_max"] = np.abs(ens_ess)
    out["ens12__signed_loss"] = ens_ess
    out_df = pl.DataFrame(out)

    out_path = Path(_expand(args.out))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weights = ",".join(s["fname"] for s in specs)
    with out_path.open("w") as fh:
        fh.write(
            f"# model=pangolin_v2_prob members={'+'.join(member_names)}+ens12 "
            f"window={W} crop={EXPECTED_CROP} input_len={L} channels={sorted(set(channels))} "
            f"shard={args.shard}/{args.num_shards} inference_build=GRCh38 "
            f"score_sign=positive_native_site_loss delta_max=abs_exon_site_score "
            f"signed_loss=exon_site_score genome={_expand(args.genome)}\n"
        )
        fh.write(f"# weights={weights}\n")
        fh.write(out_df.write_csv(separator="\t"))
    logger.info("wrote %s (%d rows, %d cols) | %d exons | %.1fs",
                out_path, out_df.height, out_df.width, n_exons, time.time() - t0)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepped", required=True, help="variants.prepped(.deletions).tsv from opensplice_prep.py")
    p.add_argument("--genome", required=True, help="GRCh38 genome .fa.h5 (OpenSplice coords are GRCh38)")
    p.add_argument("--pangolin-dir", default=os.environ.get("PANGOLIN_ROOT"),  # release copy: no private default
                   help="Pangolin repo dir (holds pangolin/model.py and pangolin/models/*.v2); "
                        "default $PANGOLIN_ROOT")
    p.add_argument("--window", type=int, default=1024, help="scoring window W (must match the prep)")
    p.add_argument("--shard", type=int, default=0, help="exon-shard index (0-based)")
    p.add_argument("--num-shards", type=int, default=1, help="number of exon shards")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None, help="cuda|cpu; default chooses cuda when available")
    p.add_argument("--limit", type=int, default=0, help="score only the first N prepped rows (smoke test)")
    p.add_argument("--check", action="store_true", help="log a frame-gate P_ref read before scoring")
    p.add_argument("--out", required=True, help="output wide scores TSV (one shard)")
    args = p.parse_args()
    if not args.pangolin_dir:  # release copy
        p.error("--pangolin-dir (or $PANGOLIN_ROOT): a Pangolin repository checkout is required")
    return args


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    log_path = Path(_expand(args.out)).with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w")],
    )
    logger.info("CLI: %s", " ".join(sys.argv))
    score(args)


if __name__ == "__main__":
    main()
