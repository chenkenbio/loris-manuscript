#!/usr/bin/env python3
r"""Convert a loris_core SpliceTransformer checkpoint to the upstream ``{"state_dict": ...}`` layout.

The shuffle probe's SpT adapter (``sptransformer_adapter.load_sptransformer_members``) loads
the published ``SpTransformer_pytorch.ckpt`` layout: a dict whose ``state_dict`` holds the
bare ``SpTransformer`` keys. A loris_core checkpoint (``SpliceTransformerForSpliceSite``, e.g.
csp026 ``best.pt`` or ``init/sptransformer.frozen.init.pt``) wraps the same net as
``self.net``, so its keys carry a ``net.`` prefix. This script strips that prefix and saves
``{"state_dict": ...}``; the tensors are untouched. The loris_core class order
(``{none, donor, acceptor}``) is applied in the wrapper's ``forward``, not in the weights, so
the converted head keeps SpT's native order, which the adapter expects.

The checkpoint config must match the adapter's fixed construction args (dim 128,
context_len 4000, tissue_num 15, max_seq_len 8192, attn_depth 8). ``--check-ref`` asserts
that every tensor equals the published checkpoint after the adapter's ``weights_N ->
weights.N`` rename (use it on ``init.pt``, a bit-exact conversion of the published weights).

Env: ``$HOME/opt/miniforge3/envs/torch/bin/python`` (torch only).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from pathlib import Path

import torch

logger = logging.getLogger("convert_spt_ckpt")

#: construction args hard-coded in sptransformer_adapter (SPT_DIM, SPT_FLANK, ...).
ADAPTER_CONFIG = {"dim": 128, "context_len": 4000, "tissue_num": 15, "max_seq_len": 8192,
                  "attn_depth": 8}


def expand_path(path: str | os.PathLike[str]) -> str:
    """Expand ``~`` and environment variables in a path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def convert(payload: dict) -> dict[str, torch.Tensor]:
    """Strip the ``net.`` prefix from a loris_core SpT checkpoint's state dict.

    Parameters
    ----------
    payload : dict
        Loaded loris_core checkpoint with ``state_dict`` and ``config`` keys.

    Returns
    -------
    dict of str to torch.Tensor
        Bare ``SpTransformer`` state dict.
    """
    config = payload["config"]
    bad = {k: (config.get(k), v) for k, v in ADAPTER_CONFIG.items() if config.get(k) != v}
    assert not bad, f"config differs from the adapter's construction args (got, want): {bad}"
    state = payload["state_dict"]
    assert all(k.startswith("net.") for k in state), "expected every key under net."
    return {k[len("net."):]: v for k, v in state.items()}


def check_ref(state: dict[str, torch.Tensor], ref_path: str) -> None:
    """Assert ``state`` equals the published checkpoint tensor by tensor.

    Parameters
    ----------
    state : dict of str to torch.Tensor
        Converted state dict.
    ref_path : str
        Published ``SpTransformer_pytorch.ckpt``.
    """
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)["state_dict"]
    ref = {re.sub(r"\.weights_(\d+)$", r".weights.\1", k): v for k, v in ref.items()}
    assert set(state) == set(ref), (
        f"key sets differ: only converted {sorted(set(state) - set(ref))[:5]}, "
        f"only ref {sorted(set(ref) - set(state))[:5]}")
    diff = [k for k in state if not torch.equal(state[k], ref[k])]
    assert not diff, f"{len(diff)} / {len(state)} tensors differ from {ref_path}: {diff[:5]}"
    logger.info("check-ref OK: all %d tensors identical to %s", len(state), ref_path)


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt", type=expand_path,
                   help="loris_core SpliceTransformerForSpliceSite checkpoint (e.g. csp026 best.pt).")
    p.add_argument("-o", "--out", type=expand_path, required=True,
                   help="output checkpoint ({'state_dict': ...}, the adapter's layout).")
    p.add_argument("--check-ref", type=expand_path, default=None,
                   help="published SpTransformer_pytorch.ckpt; assert every tensor is identical.")
    return p.parse_args()


def main() -> None:
    """CLI entry point: loris_core SpT checkpoint -> upstream layout."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    logger.info("cmd: %s", " ".join(sys.argv))
    logger.info("cwd: %s", os.getcwd())

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    logger.info("%s: model_class=%s config=%s", args.ckpt, payload.get("model_class"),
                payload.get("config"))
    state = convert(payload)
    if args.check_ref:
        check_ref(state, args.check_ref)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "source": args.ckpt}, args.out)
    logger.info("wrote %d tensors -> %s in %.1fs", len(state), args.out, time.time() - t0)


if __name__ == "__main__":
    main()
