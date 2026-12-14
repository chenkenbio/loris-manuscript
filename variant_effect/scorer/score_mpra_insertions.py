#!/usr/bin/env python3
"""csp043: run a lab MPRA scorer with an insertion path (Vex-seq's 9 1-nt insertions).

The analysis repo's two lab scorers raise on insertions: ``spliceai-pangolin_FT/pipeline/
score_mpra_variants.py`` (``--scorer loris_core``: SpliceAI / Pangolin / AlphaGenome /
SpliceTransformer / joint-base / lncRNA-only checkpoints, L = 2 * flank + W) and
``splicebert_ft/pipeline/score_mpra_variants.py`` (``--scorer splicebert``, 1024 nt, flank 0).
This imports the chosen one read-only, swaps its ``MpraVariantDataset`` for a subclass that also
builds insertion items, and runs the scorer's own ``main()`` on the remaining arguments: same
CLI, score, QC and outputs (log beside ``--out-tsv``). SNV / deletion items are the parent's
own, so their scores are bit-identical to the scorer's.

Insertion item (``k = len(alt) - len(ref) > 0``; ``alt`` must start with ``ref``, the VCF
anchor), as the scorers' deletion path:

* ref window = the genome (unchanged).
* alt window, plus frame, 5'-anchored: ``genome[:v] + alt + genome[v + len(ref):]`` trimmed to
  the window length at the 3' end (the deletion path pads it there instead).
* Site reads: the REF index is the native one. The ALT index is the scorer's own
  ``_alt_index`` with ``del_len = -k`` and ``d0 = v + len(alt)``: a site 3' of the ref block
  (plus frame) moves by +k, any other site stays. The input-frame index is reflected to the
  plus frame and back on ``-``, then mapped to the output frame and clamped, as for deletions.
  No site is destroyed.

Usage (``PYTHONPATH`` = this repository's root, for ``import loris_core``, as for the scorers)::

    python score_mpra_insertions.py --scorer loris_core --ckpt ... --out-tsv ... \\
        --refined data/scores/full_set/inputs/vexseq.insertions.tsv --genome-h5 GRCh38.h5 \\
        --key-col ID --pos-col pos_hg38 --snv-filter-col ""

``test_score_mpra_insertions.py`` holds the gates (identity-model alignment, SNV / deletion
items identical to the parent's).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

SCORERS: dict[str, Path] = {  # release copy: the bundled lab scorers
    "loris_core": Path(__file__).resolve().parent / "score_mpra_variants.py",
    "splicebert": Path(__file__).resolve().parents[1] / "splicebert/score_mpra_variants.py",
}


def import_scorer(name: str) -> ModuleType:
    """Import a lab scorer (read-only) and patch in the insertion-aware dataset class."""

    path = SCORERS[name]
    spec = importlib.util.spec_from_file_location(f"score_mpra_{name}", path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    setattr(mod, "MpraVariantDataset",
            (loris_core_dataset if name == "loris_core" else splicebert_dataset)(mod))
    return mod


def _insert(codes: np.ndarray, v: int, ref: str, alt: str, mod: ModuleType) -> np.ndarray:
    """5'-anchored alt window: ``alt`` replaces the ref block at ``v``, 3' end trimmed."""

    assert alt.upper().startswith(ref.upper()), (ref, alt)
    out = np.concatenate([codes[:v], mod._encode(alt), codes[v + len(ref):]])
    return out[:codes.shape[0]]


def loris_core_dataset(mod: ModuleType) -> type:
    """``mod.MpraVariantDataset`` (csp001 scorer) + insertion items."""

    class InsertionDataset(mod.MpraVariantDataset):
        """csp001 scorer dataset; insertions get a 5'-anchored, 3'-trimmed alt window."""

        def __getitem__(self, i: int) -> dict:
            r = self.rows[i]
            k = len(r["alt"]) - len(r["ref"])
            if k <= 0:
                return super().__getitem__(i)
            geo = mod.compute_geometry(int(r[self.pos_col]), r["strand"], int(r["dist_to_donor"]),
                                       int(r["dist_to_acceptor"]), self.flank, self.window)
            start, length, v = geo["start"], geo["length"], geo["plus_idx"]
            codes = self._genome_handle().fetch(r["chrom"], start, start + length, reverse=False,
                                                onehot=False).astype(np.int64)
            assert codes.shape[0] == length, f"window {codes.shape[0]} != {length}"
            ref_match = int(np.array_equal(codes[v:v + len(r["ref"])], mod._encode(r["ref"])))
            alt_codes = _insert(codes, v, r["ref"], r["alt"], mod)
            reverse = r["strand"] == "-"
            d0 = v + len(r["alt"])
            idx = {}
            for site in ("donor", "acceptor"):
                idx[site] = int(np.clip(geo[f"{site}_out"], 0, self.window - 1))
                alt_in, _ = self._alt_index(geo[f"{site}_in"], reverse, d0, -k, length)
                idx[f"{site}_alt"] = int(np.clip(alt_in - self.flank, 0, self.window - 1))
            ref_codes = codes
            if reverse:
                ref_codes, alt_codes = mod._RC[ref_codes[::-1]], mod._RC[alt_codes[::-1]]
            return {
                "ref": torch.from_numpy(np.ascontiguousarray(mod._ONEHOT[ref_codes].T)),
                "alt": torch.from_numpy(np.ascontiguousarray(mod._ONEHOT[alt_codes].T)),
                "donor_idx": idx["donor"], "acceptor_idx": idx["acceptor"],
                "donor_alt_idx": idx["donor_alt"], "acceptor_alt_idx": idx["acceptor_alt"],
                "donor_deleted": 0, "acceptor_deleted": 0,
                "key": str(r[self.key_col]), "ref_match": ref_match,
                "donor_oow": int(geo["donor_oow"]), "acceptor_oow": int(geo["acceptor_oow"]),
            }

    return InsertionDataset


def splicebert_dataset(mod: ModuleType) -> type:
    """``mod.MpraVariantDataset`` (SpliceBERT 1024-nt scorer) + insertion items."""

    w = mod.WINDOW

    class InsertionDataset(mod.MpraVariantDataset):
        """SpliceBERT scorer dataset; insertions get a 5'-anchored, 3'-trimmed alt window."""

        def __getitem__(self, i: int) -> dict:
            r = self.rows[i]
            k = len(r["alt"]) - len(r["ref"])
            if k <= 0:
                return super().__getitem__(i)
            p0 = int(r[self.pos_col]) - 1
            start = p0 - w // 2
            v = p0 - start
            codes = self._genome_handle().fetch(r["chrom"], start, start + w, reverse=False,
                                                onehot=False).astype(np.int64)
            assert codes.shape[0] == w, f"window {codes.shape[0]} != {w}"
            ref_match = int(np.array_equal(codes[v:v + len(r["ref"])], mod._encode(r["ref"])))
            alt_codes = _insert(codes, v, r["ref"], r["alt"], mod)
            ref_codes = codes
            reverse = r["strand"] == "-"
            if reverse:
                ref_codes, alt_codes = mod._RC[ref_codes[::-1]], mod._RC[alt_codes[::-1]]
            v_idx = (w - 1) - v if reverse else v
            d0 = v + len(r["alt"])
            idx = {}
            for site in ("donor", "acceptor"):
                idx[site] = int(np.clip(v_idx - int(r[f"dist_to_{site}"]), 0, w - 1))
                idx[f"{site}_alt"], _ = self._alt_index(idx[site], reverse, d0, -k)
            return {
                "ref": torch.from_numpy(np.ascontiguousarray(mod._ONEHOT[ref_codes].T)),
                "alt": torch.from_numpy(np.ascontiguousarray(mod._ONEHOT[alt_codes].T)),
                "donor_idx": idx["donor"], "acceptor_idx": idx["acceptor"],
                "donor_alt_idx": idx["donor_alt"], "acceptor_alt_idx": idx["acceptor_alt"],
                "donor_deleted": 0, "acceptor_deleted": 0,
                "key": str(r[self.key_col]), "ref_match": ref_match,
            }

    return InsertionDataset


def main() -> None:
    """CLI entry point: ``--scorer``, then the scorer's own arguments."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False)
    parser.add_argument("--scorer", required=True, choices=sorted(SCORERS),
                        help="lab scorer to wrap; every other argument is passed to it")
    args, rest = parser.parse_known_args()
    mod = import_scorer(args.scorer)
    print(f"csp043 insertion wrapper {Path(__file__).resolve()} -> {SCORERS[args.scorer]}",
          flush=True)
    sys.argv = [str(Path(__file__).resolve()), *rest]  # the scorer's "CLI:" log line
    mod.main()


if __name__ == "__main__":
    main()
