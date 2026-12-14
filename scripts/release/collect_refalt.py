#!/usr/bin/env python3
r"""Member-mean REF / ALT site probabilities of the 10 release arms (``data/predictions/<benchmark>.refalt.tsv.gz``).

One benchmark per call (``opensplice``, ``vexseq``, ``fas``, ``mapsy``, ``mfass``); run after
``collect_predictions.py``: rows, their order and the key (first column) are those of
``predictions/<benchmark>.tsv.gz``. For each arm ``<arm>`` of that table, 4 columns
``<arm>.donor_ref``, ``<arm>.donor_alt``, ``<arm>.acceptor_ref``, ``<arm>.acceptor_alt``: the
member-mean probability of the donor / acceptor class at the exon's donor / acceptor site, on the
REF and on the ALT sequence (the inputs of the per-site ΔP and of the logit-scale scores of
Supplementary Tables 4-5). Sources = those of the release per-site columns
(``collect_predictions.add_persite``):

* re-scored cells (``<rescored-dir>/<benchmark>/<arm>.tsv.gz``, ``score_variants.py``): the file's
  ``donor_ref`` .. ``acceptor_alt`` text;
* every other cell: ``collect_predictions.load_sites`` (copy of ``compute_logit.load_sites``) on
  ``sources.SOURCES[(benchmark, arm)]`` (float64 member mean of the member files' REF / ALT),
  round-trip text.

Fidelity gate (``<fidelity-dir>/refalt.<benchmark>.tsv``, the schema of ``fidelity.tsv``): ALT − REF
of the written table (re-read as text) = the release ``<arm>.dP_donor`` / ``<arm>.dP_acceptor``,
exactly for source cells (0) and to the re-scored file's own rounding for re-scored cells (1e-6).

Usage (base env)::

    python collect_refalt.py --benchmark mapsy --data-dir data --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

from collect_predictions import (ARMS, BUILD, COPY_TOL, EXCLUDED, RENAME, ROOT, Fidelity, as_text, load_sites,
                                 logit_sources, shown)
from collect_controls import write_fidelity
from release_io import expand, read_tsv_str, reread_equal, setup_logging, write_tsv_gz

LOGGER = logging.getLogger("collect_refalt")
SITE = ("donor_ref", "donor_alt", "acceptor_ref", "acceptor_alt")


def arm_sites(bench: str, table: pl.DataFrame, name: str, arm: str, rescored: Path, sources: dict,
              new: set[str]) -> tuple[pl.DataFrame, str, float]:
    """REF / ALT of one arm in table order (String), its origin and the ALT − REF tolerance."""
    key = table.columns[0]
    if rescored.exists():
        r = read_tsv_str(rescored, columns=[key, *SITE])
        assert r[key].is_unique().all() and set(r[key]) == set(table[key]), f"{rescored}: keys != the table's"
        r = table.select(key).join(r, on=key, how="left", validate="1:1", maintain_order="left")
        assert r.null_count().sum_horizontal().item() == 0, f"{rescored}: empty fields"
        v = r.select(pl.col(c).cast(pl.Float64) for c in SITE)
        assert v.select(pl.all().is_between(0, 1).all()).row(0) == (True,) * 4, f"{rescored}: outside [0, 1]"
        return r.select(SITE), f"re-scored {shown(rescored)}", COPY_TOL
    src = sources[(bench, arm)]
    keys = table.select(pl.col("variant_id" if bench == "fas" else key).alias("key"))  # the scorers' key
    s = load_sites(src, keys, new)
    assert s["key"].equals(keys["key"]), f"{bench} {name}: load_sites row order"
    for c in SITE:
        s = as_text(s, c)
    return s.select(SITE), f"{src.origin} ({len(src.paths())} member files)", 0.0


def main() -> None:
    """CLI entry point: build, write, re-read and gate one benchmark."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", required=True, choices=list(BUILD))
    p.add_argument("--data-dir", required=True, help="data/ folder (reads predictions/<benchmark>.tsv.gz)")
    p.add_argument("--fidelity-dir", required=True, help="folder of the fidelity tables")
    p.add_argument("--rescored-dir", default=str(ROOT / "runs/score_variants"),
                   help="re-scored cells <dir>/<benchmark>/<arm>.tsv.gz, as collect_predictions.py "
                        "(default: runs/score_variants at the repository root)")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    bench, data = args.benchmark, expand(args.data_dir)
    release = data / f"predictions/{bench}.tsv.gz"
    key = pl.read_csv(release, separator="\t", n_rows=0).columns[0]
    dp = [f"{RENAME[a]}.dP_{s}" for a in ARMS for s in ("donor", "acceptor")]
    table = read_tsv_str(release, columns=list(dict.fromkeys([key, "variant_id" if bench == "fas" else key, *dp])))
    table = table.select(key, *[c for c in table.columns if c != key])
    LOGGER.info("%s: %s rows, key %s (from %s)", bench, f"{table.height:,}", key, release)
    sources = logit_sources()
    new = set(read_tsv_str(EXCLUDED).filter(pl.col("dataset") == bench)["id"])  # csp043 rows (Part.rows)
    out, origin, tol = table.select(key), {}, {}
    for arm in ARMS:
        name = RENAME[arm]
        site, origin[name], tol[name] = arm_sites(bench, table, name, arm,
                                                  expand(args.rescored_dir) / bench / f"{name}.tsv.gz",
                                                  sources, new)
        out = out.with_columns(site[c].alias(f"{name}.{c}") for c in SITE)
        LOGGER.info("%s %s: %s", bench, name, origin[name])
    assert out.null_count().sum_horizontal().item() == 0 and all(t == pl.String for t in out.dtypes)
    path = data / f"predictions/{bench}.refalt.tsv.gz"
    write_tsv_gz(out, path)
    back = reread_equal(path, out)
    fid = Fidelity(bench)
    f = {c: back[c].cast(pl.Float64).to_numpy() for c in back.columns[1:]}
    for name in origin:
        for s in ("donor", "acceptor"):
            d = f[f"{name}.{s}_alt"] - f[f"{name}.{s}_ref"] - table[f"{name}.dP_{s}"].cast(pl.Float64).to_numpy()
            fid.add("refalt_dP", name, f"max |{s}_alt - {s}_ref - dP_{s}|", back.height, float(np.abs(d).max()),
                    0.0, None, tol=tol[name])
    write_fidelity(fid, expand(args.fidelity_dir) / f"refalt.{bench}.tsv")
    LOGGER.info("%s DONE (%.1f s)", bench, time.time() - t0)


if __name__ == "__main__":
    main()
