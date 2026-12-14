#!/usr/bin/env python3
r"""Final checks of the release data folder (run by ``collect_release.sh`` after every step).

1. **Fidelity gate.** Merges the comparison tables every collect / compute-check step wrote to
   ``--fidelity-dir`` into one ``fidelity.tsv`` per deposit folder (``FIDELITY``: predictions,
   shuffle, accuracy, lcl, periodicity); fails if a required table, a benchmark or an arm is
   missing, if a table is not mapped to a folder, or if any gated row exceeds its tolerance
   (figure checks of a ``replaced`` cell are not gated: ``gated = false``, logged).
2. **Docs.** Every released file is named in ``data/README.md``; every column of every TSV
   table with a header is named in backticks there (the LCL table: in its ``.columns.tsv``).
3. **No stale files.** Every file outside ``logs/`` was written by this run (mtime >= ``--since``).
4. **Weights.** ``model_weights/`` is curated outside this build (``~/Documents/loris-zenodo``):
   it is only verified with its ``SHA256SUMS``.

Usage (base env)::

    python check_release.py --data-dir data --weights-dir model_weights --fidelity-dir <dir> --since <stamp>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
from pathlib import Path

import polars as pl

from release_io import expand, read_tsv_str, reread_equal, setup_logging, write_tsv

LOGGER = logging.getLogger("check_release")
BENCHMARKS = ("opensplice", "vexseq", "fas", "mapsy", "mfass")
N_ARMS = 10


def released(root: Path) -> list[Path]:
    """Files of a release folder, logs/ and SHA256SUMS excluded (relative, sorted)."""
    return sorted(p.relative_to(root) for p in root.rglob("*")
                  if p.is_file() and p.parts[len(root.parts)] != "logs" and p.name != "SHA256SUMS")


#: fidelity tables (``<fidelity-dir>/<name>.tsv``) -> ``data/<folder>/fidelity.tsv``:
#: (required, optional); an optional table is merged when its step ran (``compute_accuracy``
#: needs the 25 GB npz run of ``splice_site_accuracy/``)
FIDELITY: dict[str, tuple[list[str], list[str]]] = {
    "predictions": ([*BENCHMARKS, *(f"controls.{b}" for b in BENCHMARKS),
                     *(f"refalt.{b}" for b in BENCHMARKS), "compute_controls", "compute_logit"], []),
    "shuffle": (["shuffle.mrna", "shuffle.mrna_controls", "shuffle.lncrna", "shuffle.margin_sweep",
                 "compute_shuffle"], []),
    "accuracy": (["accuracy"], ["compute_accuracy"]),
    "lcl": (["lcl", "compute_lcl"], []),
    "periodicity": (["periodicity", "compute_opensplice"], []),
}


def merge_fidelity(fid_dir: Path, data: Path) -> None:
    """Merge the step tables per deposit folder, assert completeness / tolerances, write them."""
    found = {p.name.removesuffix(".tsv") for p in fid_dir.glob("*.tsv")}
    mapped = {n for req, opt in FIDELITY.values() for n in (*req, *opt)}
    assert not found - mapped, f"fidelity tables not mapped to a folder: {sorted(found - mapped)}"
    over = pl.col("abs_diff").cast(pl.Float64) > pl.col("tolerance").cast(pl.Float64)
    for folder, (req, opt) in FIDELITY.items():
        missing = [n for n in req if n not in found]
        assert not missing, f"{folder}: fidelity tables missing: {missing}"
        names = [*req, *(n for n in opt if n in found)]
        fid = pl.concat([read_tsv_str(fid_dir / f"{n}.tsv") for n in names])
        if folder == "predictions":
            main = fid.filter(pl.col("check") == "fig2d")
            for b in BENCHMARKS:
                n = main.filter(pl.col("benchmark") == b)["arm"].n_unique()
                assert n == N_ARMS, f"{b}: {n} arms in the heatmap gate, expected {N_ARMS}"
        bad = fid.filter(over & (pl.col("gated") == "true"))
        assert bad.is_empty(), f"{folder}: fidelity FAIL:\n{bad}"
        path = data / folder / "fidelity.tsv"
        write_tsv(fid, path)
        reread_equal(path, fid)
        gated = fid.filter(pl.col("gated") == "true").with_columns(pl.col("abs_diff").cast(pl.Float64))
        summ = (gated.group_by("benchmark", "check", maintain_order=True)
                .agg(pl.len().alias("rows"), pl.col("abs_diff").max().alias("max_abs_diff")))
        with pl.Config(tbl_rows=200, float_precision=3, tbl_width_chars=160):
            LOGGER.info("fidelity %s (%s): %d rows, every gated row within tolerance (PASS); "
                        "max |diff| per step / check:\n%s", folder, ", ".join(names), fid.height, summ)
            LOGGER.info("%s: rows over tolerance that are not gated (logged):\n%s", folder,
                        fid.filter(over & (pl.col("gated") == "false"))
                        .select("benchmark", "check", "column", "metric", "ours", "figure", "abs_diff"))
            if folder == "predictions":
                cells = (fid.filter(pl.col("check") == "fig2d")
                         .select("benchmark", "column", "action", "figure", "metric_before", "metric_after"))
                LOGGER.info("cells not copied (heatmap metric before / after):\n%s",
                            cells.filter(pl.col("action") != "copied"))


def check_docs(root: Path) -> int:
    """Files and table columns named in ``root/README.md``; returns the number of problems."""
    readme = (root / "README.md").read_text()
    ticked = set(re.findall(r"`([^`\n]+)`", readme))
    n_bad = 0
    for rel in released(root):
        if rel.name == "README.md":
            continue
        # weights: the model folder + the file name; data: the path below its first folder
        names = ([rel.parts[0], rel.name] if root.name == "model_weights" else [str(Path(*rel.parts[1:]))])
        for nm in names:
            if nm not in readme:
                LOGGER.error("docs: %s/%s: %r not in README.md", root.name, rel, nm)
                n_bad += 1
        if rel.name.endswith((".tsv", ".tsv.gz")):
            cols = pl.read_csv(root / rel, separator="\t", infer_schema=False, n_rows=1).columns
            doc = ticked
            sidecar = root / rel.parent / (rel.name.removesuffix(".gz").removesuffix(".tsv") + ".columns.tsv")
            if sidecar.exists():
                doc = set(read_tsv_str(sidecar)["column"])
            miss = [c for c in cols if c not in doc]
            if miss:
                LOGGER.error("docs: %s/%s: undocumented columns %s", root.name, rel, miss)
                n_bad += 1
    LOGGER.info("docs %s: %d files checked, %d problems", root.name, len(released(root)), n_bad)
    return n_bad


def check_stale(root: Path, since: float) -> int:
    """Files older than this run (left by an older build); returns their number."""
    old = [rel for rel in released(root) if (root / rel).stat().st_mtime < since]
    for rel in old:
        LOGGER.error("stale: %s/%s predates this run (not written by any step): remove it by hand", root.name, rel)
    LOGGER.info("stale %s: %d of %d files older than this run", root.name, len(old), len(released(root)))
    return len(old)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--weights-dir", required=True)
    p.add_argument("--fidelity-dir", required=True)
    p.add_argument("--since", required=True, help="stamp file touched at the start of the run")
    args = p.parse_args()
    setup_logging()
    data, mw = expand(args.data_dir), expand(args.weights_dir)
    merge_fidelity(expand(args.fidelity_dir), data)
    since = expand(args.since).stat().st_mtime
    n_bad = check_docs(data) + check_stale(data, since)
    assert n_bad == 0, f"{n_bad} doc / stale problems (see above)"
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=mw, check=True)
    LOGGER.info("weights %s: sha256sum -c OK (curated outside this build, not rewritten)", mw)
    LOGGER.info("check_release: PASS")


if __name__ == "__main__":
    main()
