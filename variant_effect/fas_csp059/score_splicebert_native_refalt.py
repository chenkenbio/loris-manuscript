#!/usr/bin/env python3
"""csp059: SpliceBERT native 900/300 scorer with the exact-site REF / ALT saved per member.

The native scorer (``analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/pipeline/
score_native.py``, the csp033 scorer + ``--member-pattern`` / ``--table mfass``) reads each
site twice, ``read_site`` -> (max within +-3 of index 450, index 450), but saves the
``donor_ref ... acceptor_alt`` columns of the +-3 read only; the exact read survives as the
``score_exact`` Δ. This wrapper imports it read-only and replaces ``read_site`` by one that
returns the exact read twice, so the scorer's own ``score()`` writes, per member,
``score = score_exact = Σ(alt - ref)`` and ``donor_ref, donor_alt, acceptor_ref,
acceptor_alt`` at the exact site (deleted site -> alt 0, as before). Everything else
(geometry, members, fp16 autocast, ref caching, gates) is the scorer's. The +-3 reads stay
in the stored csp033 / csp040 member files.

The scorer's ``main()`` is not called (it logs into the csp040 folder): this ``main()``
parses the scorer's own CLI (``score_native.parse_args``) and logs to
``<out-dir>/../logs/``.

Usage (randi, ``PYTHONPATH`` = this repository's root, for ``import loris_core``)::

    python score_splicebert_native_refalt.py --table opensplice --subset snv --shard 0 \\
        --n-shards 2 --refined <csp052 table> --member-pattern SpliceBERT.SpliceAI-GTEx.{y}.pt \\
        --out-prefix splicebert.base --out-dir scores/opensplice_snv/preds/shards/s0of2

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

SCORER = (Path(__file__).resolve().parents[1]  # release copy: bundled csp040 native scorer
          / "splicebert/native_csp040/pipeline/score_native.py")
LOGGER = logging.getLogger("score_splicebert_native_refalt")


def import_scorer(path: Path = SCORER) -> ModuleType:
    """Import the native scorer read-only (as module ``score_native``)."""

    spec = importlib.util.spec_from_file_location("score_native", path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def exact_twice(mod: ModuleType):
    """A ``read_site`` that returns the scorer's exact read (index 450) in both slots."""

    orig = mod.read_site

    def read_site(p: torch.Tensor, offset: int) -> tuple[np.ndarray, np.ndarray]:
        _, exact = orig(p, offset)
        return exact, exact.copy()

    return read_site


def main() -> None:
    """CLI entry point: the scorer's own arguments, exact-site read in every column."""

    sn = import_scorer()
    args = sn.parse_args()
    out_dir = Path(os.path.expanduser(args.out_dir)).resolve()
    # the scorer's default --out-dir is inside the csp040 folder (read-only here)
    assert Path(__file__).resolve().parent in out_dir.parents, f"--out-dir outside csp059: {out_dir}"
    log_dir = out_dir.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / (f"score_splicebert_native_refalt.{args.out_prefix}.{args.table}."
                     f"{args.subset}.s{args.shard}of{args.n_shards}."
                     f"{datetime.now():%Y%m%d-%H%M%S}.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log)])
    LOGGER.info("CLI: %s", " ".join(sys.argv))
    LOGGER.info("cwd=%s scorer=%s (read-only; read_site -> exact read twice)", os.getcwd(),
                sn.__file__)
    assert not args.gate, "--gate (parity) is not part of csp059"
    setattr(sn, "read_site", exact_twice(sn))  # looked up at call time by score / score_refs
    sn.score(args)
    LOGGER.info("log: %s", log)


if __name__ == "__main__":
    main()
