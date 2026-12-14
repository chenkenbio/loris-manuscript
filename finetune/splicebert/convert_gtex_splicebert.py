#!/usr/bin/env python3
r"""Wrap the pretrained **SpliceBERT.SpliceAI-GTEx** (mRNA-trained) weights into
self-describing loris_core checkpoints -- the Step-5 comparison arm for csp002.

The shipped ``SpliceBERT.SpliceAI-GTEx.<year>.pt`` files are *raw*
``BertForTokenClassification`` state dicts (keys ``bert.*`` + a 3-class
``classifier.*`` head, class order ``{0: none, 1: donor, 2: acceptor}``). This script
loads each one, re-homes it under the
:class:`~loris_core.models.splicebert.SpliceBERTForSpliceSite` adapter (whose HF model
lives at ``self.bert``, so every raw key is prefixed with ``bert.``), and saves a
checkpoint that ``predict_to_npz.py`` / :func:`loris_core.train.checkpoint.load_model`
can score exactly like the lncRNA-FT checkpoints.

Correctness gate: strict ``load_state_dict`` (no missing / unexpected keys) + a
round-trip ``load_model`` -> forward ``(1, 4, window)`` -> ``.logits (1, window, 3)``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
import time
from pathlib import Path

import torch

from loris_core.models.splicebert import SpliceBERTConfig, SpliceBERTForSpliceSite
from loris_core.train.checkpoint import load_model, save_checkpoint

logger = logging.getLogger("convert_gtex_splicebert")

DEFAULT_BASE = Path.home() / "bigdata" / "models" / "SpliceBERT" / "models" / "SpliceBERT.1024nt"
DEFAULT_SRC = (Path(__file__).resolve().parents[1] / "splicebert"
               / "SpliceBERT_on_SpliceAI-GTEx.model_weights")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default=str(DEFAULT_BASE),
                   help="pretrained SpliceBERT HF dir (only its config is used, for the architecture)")
    p.add_argument("--src-dir", default=str(DEFAULT_SRC),
                   help="dir with SpliceBERT.SpliceAI-GTEx.<year>.pt raw state dicts")
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "splicebert" / "gtex_wrapped"),
                   help="output dir for wrapped *.ckpt.pt")
    p.add_argument("--years", nargs="+", default=["2020", "2021", "2022", "2023", "2024"])
    p.add_argument("--num-classes", type=int, default=3)
    p.add_argument("--flank", type=int, default=0)
    p.add_argument("--window", type=int, default=1024, help="round-trip check window length")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("command: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("cwd: %s", Path.cwd())

    from transformers import AutoModelForTokenClassification

    base = Path(args.base_model).expanduser()
    src = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Architecture-defining config: SpliceBERT.1024nt with a `num_classes`-way head.
    hf_config = AutoModelForTokenClassification.from_pretrained(
        str(base), num_labels=args.num_classes,
    ).config.to_dict()

    for year in args.years:
        raw_path = src / f"SpliceBERT.SpliceAI-GTEx.{year}.pt"
        if not raw_path.exists():
            logger.warning("skip %s: missing %s", year, raw_path)
            continue
        raw = torch.load(raw_path, map_location="cpu", weights_only=False)
        # adapter nests the HF model at self.bert -> prefix every raw key with "bert."
        prefixed = {f"bert.{k}": v for k, v in raw.items()}

        model = SpliceBERTForSpliceSite(SpliceBERTConfig(
            hf_config=hf_config, num_classes=args.num_classes,
            flanking_size=args.flank, base_model_path=str(base),
        ))
        result = model.load_state_dict(prefixed, strict=True)
        assert not result.missing_keys and not result.unexpected_keys, result

        out = out_dir / f"SpliceBERT.SpliceAI-GTEx.{year}.ckpt.pt"
        save_checkpoint(
            out, model.eval(),
            meta={
                "family": "splicebert", "member": f"gtex_{year}",
                "source": str(raw_path), "trained_on": "SpliceAI-GTEx (mRNA)",
                "flanking_size": args.flank, "num_classes": args.num_classes,
                "note": "mRNA-trained SpliceBERT rewrapped in the loris_core adapter; "
                        "csp002 Step-5 comparison arm",
            },
        )

        # round-trip gate
        reloaded = load_model(out, map_location="cpu")
        x = torch.zeros(1, 4, args.window); x[0, 0, :] = 1.0
        with torch.no_grad():
            logits = reloaded(x).logits
        expected = (1, args.window, args.num_classes)
        if tuple(logits.shape) != expected:
            raise AssertionError(f"{year}: round-trip logits {tuple(logits.shape)} != {expected}")
        logger.info("wrapped GTEx %s -> %s  (round-trip logits %s)", year, out, tuple(logits.shape))

    logger.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
