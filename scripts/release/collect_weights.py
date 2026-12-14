#!/usr/bin/env python3
r"""Copy one final LORIS model's checkpoints into ``model_weights/<model>/`` (verbatim, sha256 checked).

One model per call (``collect_release.sh`` runs the five in parallel):

* ``spliceai-loris``: 5 members ``m1..m5`` (``spliceai.lncrna.ens``);
* ``pangolin-loris``: 12 members ``r{1,2,3}t{0,2,4,6}`` (``pangolin.lncrna.ens12``);
* ``alphagenome-loris``: one decoder-LoRA adapter (``ag.decFT.lr5e-4.S16384``), fp32 copy;
* ``splicebert-loris``: 5 seeds ``seed2020..2024`` (``splicebert.lncrna.ens`` = mlm-mRNA-lncRNA-ft);
* ``sptransformer-loris``: one fully fine-tuned network (``spt.fullFT.lr1e-4``).

Per member: the checkpoint (source file name kept), ``config.json`` and ``summary.json`` of the
run (verbatim; their absolute paths are training-time records). Cross-checks (any failure exits
non-zero): sha256 equal to every frozen copy of the same weights (``/data0/models`` releases, the
analysis repo's ``.claude/skills/cisplice_spliceai_series`` weights + manifest); the member list
equals the model names of the exact-site score caches the figures read; tensors equal to the
re-exported copies the scorers loaded where those are not byte copies (SpliceBERT raw HF / flank-0
exports, AlphaGenome bf16 original). Writes ``<model>/manifest.tsv`` (file, sha256, bytes, source, tensors, parameters).

Usage (base env)::

    python collect_weights.py --model spliceai-loris --out-dir model_weights

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import polars as pl
import torch

from release_io import (ANALYSIS, copy_verbatim, expand, read_tsv_str, rel_source, reread_equal,
                        setup_logging, sha256_of, write_tsv)

LOGGER = logging.getLogger("collect_weights")
FT = ANALYSIS / "analysis/spliceai-pangolin_FT"
SKILL = ANALYSIS / ".claude/skills/cisplice_spliceai_series"  # data: weight copies + manifest.json (sha256 check)
CACHE = FT / "csp049.exact_site_readout/figures_exact/caches"
AG_RUN = ANALYSIS / "analysis/alphagenome_ft/csp027.alphagenome_lncRNA_PEFT/runs/dec.lr5e-4.S16384"
SB = ANALYSIS / "analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft"
SPT_RUN = ANALYSIS / "analysis/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/runs/full.lr1e-4"
FROZEN_SAI = Path("/data0/models/spliceai-loris/v0.1")
FROZEN_SB = Path("/data0/models/splicebert-loris/v0.1")
PANGOLIN_MEMBERS = [f"r{r}t{t}" for r in (1, 2, 3) for t in (0, 2, 4, 6)]

#: model -> list of (member dir in the release, source run dir, checkpoint file name)
MODELS: dict[str, list[tuple[str, Path, str]]] = {
    "spliceai-loris": [(f"m{k}", FT / f"spliceai.ss-class.FT/lncrna/m{k}", "best.pt") for k in range(1, 6)],
    "pangolin-loris": [(m, FT / f"pangolin.ss-class.FT/lncrna/{m}", "best.pt") for m in PANGOLIN_MEMBERS],
    "alphagenome-loris": [("", AG_RUN, "best.lncrna.fp32.pt")],
    "splicebert-loris": [(f"seed{y}", SB / f"runs/seed{y}", "best.pt") for y in range(2020, 2025)],
    "sptransformer-loris": [("", SPT_RUN, "best.lncrna.pt")],
}


def load_ckpt(path: Path) -> dict:
    """``torch.load`` a loris_core checkpoint on CPU (dict with ``state_dict``, ``config``, ``meta``)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert isinstance(ck, dict) and "state_dict" in ck, f"{path}: not a loris_core checkpoint"
    return ck


def same_tensors(a: dict, b: dict, what: str) -> None:
    """Assert two state dicts have the same keys and bit-identical tensors."""
    assert a.keys() == b.keys(), f"{what}: key sets differ"
    bad = [k for k in a if not torch.equal(a[k], b[k])]
    assert not bad, f"{what}: {len(bad)} tensors differ, e.g. {bad[:3]}"
    LOGGER.info("check: %s: %d tensors bit-identical", what, len(a))


def cross_check(model: str, member: str, src: Path, sha: str, ck: dict) -> list[str]:
    """Model-specific checks of one copied checkpoint; returns the check notes logged."""
    notes = []
    if model == "spliceai-loris":
        frozen = FROZEN_SAI / f"weights/spliceai/lncrna/{member}/best.pt"
        skill = SKILL / f"weights/spliceai/lncrna/{member}/best.pt"
        man = json.loads((FROZEN_SAI / "manifest.json").read_text())["models"][f"spliceai.lncrna.{member}"]
        smf = json.loads((SKILL / "manifest.json").read_text())["models"][f"spliceai.lncrna.{member}"]
        assert sha256_of(frozen) == sha == man["sha256"], f"{member}: frozen spliceai-loris v0.1 differs"
        assert sha256_of(skill) == sha == smf["sha256"], f"{member}: skill copy differs"
        notes.append("sha256 = /data0/models/spliceai-loris/v0.1 + skill copy (+ both manifests)")
    elif model == "pangolin-loris":
        smf = json.loads((SKILL / "manifest.json").read_text())["models"][f"pangolin.lncrna.{member}"]
        skill = SKILL / smf["rel_path"]
        assert sha256_of(skill) == sha == smf["sha256"], f"{member}: skill copy differs"
        notes.append("sha256 = skill copy (+ skill manifest)")
    elif model == "alphagenome-loris":
        meta = ck["meta"]
        assert meta["set_compute"]["from"].endswith("dec.lr5e-4.S16384/best.lncrna.pt"), meta["set_compute"]
        same_tensors(ck["state_dict"], load_ckpt(src / "best.lncrna.pt")["state_dict"],
                     "AG fp32 copy vs best.lncrna.pt (bf16 compute flag only)")
        base = Path(ck["config"]["base_weights"])
        if base.exists():
            assert sha256_of(base) == ck["config"]["base_sha256"], f"{base}: sha256 != recorded base_sha256"
            notes.append(f"base weights {base.name} sha256 = recorded {ck['config']['base_sha256']}")
        else:
            LOGGER.warning("base weights %s not on this host: sha256 not re-checked", base)
        notes.append("tensors = best.lncrna.pt")
    elif model == "splicebert-loris":
        y = member.removeprefix("seed")
        sd = ck["state_dict"]
        raw = {k.removeprefix("bert."): v for k, v in sd.items()}
        export = SB / f"models/csp040.{y}.pt"
        same_tensors(raw, torch.load(export, map_location="cpu"), f"{member} vs models/csp040.{y}.pt (native scorer)")
        frozen = FROZEN_SB / f"model/seed{y}.pt"
        man = json.loads((FROZEN_SB / "manifest.json").read_text())["models"][member]
        assert sha256_of(frozen) == sha256_of(export) == man["sha256"], f"{member}: frozen splicebert-loris differs"
        flank0 = load_ckpt(SB / f"ckpt_flank0/csp040.seed{y}.flank0.ckpt.pt")["state_dict"]
        same_tensors(sd, flank0, f"{member} vs ckpt_flank0 (lab scorer)")
        notes.append("tensors = models/csp040.<y>.pt = /data0/models/splicebert-loris/v0.1 = ckpt_flank0")
    return notes


def check_members(model: str) -> None:
    """Member list = the model names of the exact-site score caches / scorer inputs."""
    if model in ("spliceai-loris", "pangolin-loris"):
        fam = model.split("-")[0]
        for panel in ("snv", "del_inputs"):
            names = (pl.scan_parquet(CACHE / panel / "predictions.parquet").select("model").unique()
                     .collect()["model"].to_list())
            got = sorted(n.split(".")[-1] for n in names if n.startswith(f"{fam}.lncrna.")
                         and not n.endswith((".ens", ".ens12")))
            want = sorted(m for m, _, _ in MODELS[model])
            assert got == want, f"{model}: cache {panel} members {got} != {want}"
        LOGGER.info("check: %s members = %s.lncrna.* members of the exact caches (snv, del)", model, fam)


def main() -> None:
    """CLI entry point: copy and check one model."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--out-dir", required=True, help="model_weights/ folder")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    out = expand(args.out_dir) / args.model
    rows = []
    for member, run, ckpt_name in MODELS[args.model]:
        dst_dir = out / member if member else out
        for name in (ckpt_name, "config.json", "summary.json"):
            src = run / name
            sha = copy_verbatim(src, dst_dir / name)
            row = {"file": str((dst_dir / name).relative_to(out.parent)), "member": member or "-",
                   "bytes": str(src.stat().st_size), "sha256": sha, "source": rel_source(src),
                   "n_tensors": None, "n_float_values": None, "best_epoch": None, "checks": None}
            if name == ckpt_name:
                ck = load_ckpt(dst_dir / name)
                sd = ck["state_dict"]
                row["n_tensors"] = str(len(sd))
                row["n_float_values"] = str(sum(t.numel() for t in sd.values() if t.is_floating_point()))
                row["best_epoch"] = str(ck["meta"]["epoch"])
                row["checks"] = "; ".join(cross_check(args.model, member, run, sha, ck))
                LOGGER.info("%s %s: %s tensors, %s float values, model_class %s", args.model, member or "-",
                            row["n_tensors"], row["n_float_values"], ck.get("model_class"))
            rows.append(row)
    check_members(args.model)
    man = pl.DataFrame(rows, schema={k: pl.String for k in rows[0]})
    write_tsv(man, out / "manifest.tsv")
    back = reread_equal(out / "manifest.tsv", man)
    for r in back.iter_rows(named=True):
        assert sha256_of(out.parent / r["file"]) == r["sha256"], r["file"]
    LOGGER.info("%s DONE: %d files (%.1f s)", args.model, back.height, time.time() - t0)


if __name__ == "__main__":
    main()
