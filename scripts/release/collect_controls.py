#!/usr/bin/env python3
r"""Exact-site predictions of the three SpliceAI control arms (``data/predictions/controls.<benchmark>.tsv.gz``).

One benchmark per call (``opensplice``, ``vexseq``, ``fas``, ``mapsy``, ``mfass``); run after
``collect_predictions.py`` (the rows and their order are those of ``predictions/<benchmark>.tsv.gz``,
whose first column is also the key here). Arms (Fig. 2c, Supplementary Table 1):

* ``spliceai.mrna_ft``: mRNA-FT (control), matched mRNA fine-tuning (csp060 handle ``novmrnaFT``),
  members ``.m1`` .. ``.m5``;
* ``spliceai.lncrna_ft``: lncRNA-FT (control), matched lncRNA fine-tuning (csp060 handle
  ``novlncFT``), members ``.m1`` .. ``.m5``;
* ``spliceai.joint``: joint-train (control), mRNA + lncRNA training from scratch (handle
  ``joint-base`` / ``jointbase``: csp038 seeds, scored by csp055 / csp059), members ``.s0`` .. ``.s4``.

Columns: the key, the 3 ensemble scores, the per-site ΔP of each arm (``<arm>.dP_donor``,
``<arm>.dP_acceptor``), the 15 member scores. Score = exact-site ΔP (as the release tables); every
value is the text of the file the csp060 compute (``compute_rigorous.py``) read, or computed as it
computed it:

* ensemble = the scorer's ``<arm>.ens.tsv`` (member mean) where the analysis read that file; the
  member mean of the ``score`` column (polars, as ``compute_pr.csp043_mean``) on the csp043 rows
  (MFASS: the 91 GRCh37 SNVs; Vex-seq: the 9 insertions); FAS: Σ_site (member-mean ALT −
  member-mean REF), as ``compute_fas.load_arm``;
* members = the member file's ``score`` (FAS: the member's Σ (ALT − REF), as ``load_arm``);
* per-site ΔP = member-mean ALT − member-mean REF at the site (float64 mean of the member files'
  REF / ALT text), round-trip text.

MFASS keeps the analysis's genome split: GRCh38 scores for 27,642 rows and GRCh37 for the 91
csp043 rows (the 10 release arms were re-scored on GRCh37 for every row; the controls were not).

Fidelity gate (``<fidelity-dir>/controls.<benchmark>.tsv``, the schema of ``fidelity.tsv``):
the Supplementary Table 1 metric of every arm and member recomputed from the written table (re-read
as text) with the release labels (``collect_predictions.fig2d_metric``) vs the csp060 tables
``five_datasets.tsv`` / ``members.tsv`` (1e-9); OpenSplice ensembles and members vs the 590,104-row
caches the R_del / ρ_all compute read (0); ens = member mean (1e-9); dP_donor + dP_acceptor =
ensemble (1e-6).

Usage (base env)::

    python collect_controls.py --benchmark mapsy --data-dir data --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from collect_predictions import EXCLUDED, Fidelity, as_text, fig2d_metric
from release_io import (ANALYSIS, MANUSCRIPT, expand, read_tsv_str, rel_source, reread_equal, setup_logging,
                        write_tsv, write_tsv_gz)

LOGGER = logging.getLogger("collect_controls")
#: csp060 rigorous_test (novel mRNA-FT / lncRNA-FT: scores, caches, tables)
CSP060 = ANALYSIS / "analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test"
#: csp055 joint-base exact scores (extended_fig_training_arms/score_arms{,_small}.sh)
ARMS_DIR = MANUSCRIPT / "figures/extended_fig_training_arms/data/scores"
#: csp059 wave 2 FAS member files (joint-base)
CSP059_FAS = MANUSCRIPT / "figures/supp_logit_scale/csp059.refalt_exact/scores/fas/preds"
SITE = ("donor_ref", "donor_alt", "acceptor_ref", "acceptor_alt")
BENCH_NAME = {"opensplice": "OpenSplice", "vexseq": "Vex-seq", "fas": "FAS", "mapsy": "MaPSy", "mfass": "MFASS"}
TOL, COPY_TOL = 1e-9, 1e-6


@dataclass(frozen=True)
class Part:
    """One source folder of an arm on a benchmark.

    Attributes
    ----------
    folder : Path
        Folder of the member files (and of the ensemble file when ``ens == "file"``).
    key : str
        Key column of its files.
    rows : str
        ``all`` (every table row the files hold; parts disjoint), ``old`` / ``new`` (the rows
        outside / inside the benchmark's csp043 set).
    ens : str
        ``file`` (the arm's ensemble file), ``mean`` (member mean of ``score``), ``sites``
        (Σ_site member-mean ALT − REF).
    """

    folder: Path
    key: str
    rows: str = "all"
    ens: str = "file"


@dataclass(frozen=True)
class Arm:
    """A control arm: ensemble file stem (= the csp060 compute's model id), (member file stem, release
    suffix) pairs, and whether it is a csp060 matched arm (else joint-base, csp055 / csp059)."""

    ens_stem: str
    members: tuple[tuple[str, str], ...]
    matched: bool = True


def novel(fam: str) -> Arm:
    """csp060 arm ``spliceai.<fam>`` (members m1..m5)."""
    return Arm(f"spliceai.{fam}.ens", tuple((f"spliceai.{fam}.m{k}", f"m{k}") for k in range(1, 6)))


JOINT_SEEDS = (("s0", "09"), ("s1", "07"), ("s2", "11"), ("s3", "07"), ("s4", "11"))  # gmean epochs
#: release column -> arm (the shuffle deposit uses the same three names)
ARMS: dict[str, Arm] = {
    "spliceai.mrna_ft": novel("novmrnaFT"),
    "spliceai.lncrna_ft": novel("novlncFT"),
    "spliceai.joint": Arm("jointbase.ens", tuple((f"joint-base.{s}.ep{e}", s) for s, e in JOINT_SEEDS), False),
}
#: joint-base FAS member stems of csp059 (no hyphen)
JOINT_FAS = {f"joint-base.{s}.ep{e}": f"jointbase.{s}.ep{e}" for s, e in JOINT_SEEDS}


def novel_parts(bench: str) -> list[Part]:
    """Source parts of the csp060 arms (``run_mpra_eval.sh`` on randi, ``score_small.sh`` on lab0)."""
    mpra, sc = CSP060 / "mpra-eval", CSP060 / "scores"
    return {
        "opensplice": [Part(mpra / "eval_opensplice_snv/preds", "variant_id"),
                       Part(mpra / "eval_opensplice_del/preds", "variant_id")],
        "mfass": [Part(mpra / "eval_mfass/preds", "id", "old"), Part(sc / "mfass_g37/preds", "id", "new", "mean")],
        "vexseq": [Part(sc / "vexseq_snv/preds", "variant_key", "old"), Part(sc / "vexseq_del/preds", "ID", "old"),
                   Part(sc / "vexseq_g2/preds", "ID", "new", "mean")],
        "mapsy": [Part(sc / "mapsy/preds", "variant_key")],
        "fas": [Part(sc / "fas/preds", "variant_id", ens="sites")],
    }[bench]


def joint_parts(bench: str) -> list[Part]:
    """Source parts of joint-base (csp055 ``score_arms{,_small}.sh``; FAS csp059 wave 2)."""
    op, sm = ARMS_DIR / "opensplice_exact", ARMS_DIR / "small_exact"
    return {
        "opensplice": [Part(op / "snv/preds", "variant_id"), Part(op / "del/preds", "variant_id")],
        "mfass": [Part(sm / "mfass/preds", "id", "old"), Part(sm / "mfass_g37/preds", "id", "new", "mean")],
        "vexseq": [Part(sm / "vexseq_snv/preds", "variant_key", "old"), Part(sm / "vexseq_del/preds", "ID", "old"),
                   Part(sm / "vexseq_g2/preds", "ID", "new", "mean")],
        "mapsy": [Part(sm / "mapsy/preds", "variant_key")],
        "fas": [Part(CSP059_FAS, "variant_id", ens="sites")],
    }[bench]


#: the analysis caches the OpenSplice ρ_all / R_del compute read (590,104 rows; exact match asserted)
LAB_CACHE = {"spliceai.mrna_ft": CSP060 / "opensplice_lab", "spliceai.lncrna_ft": CSP060 / "opensplice_lab",
             "spliceai.joint": ARMS_DIR / "opensplice_exact/lab"}
FIVE = CSP060 / "tables/five_datasets.tsv"
MEMBERS_TSV = CSP060 / "tables/members.tsv"


def member_path(part: Part, stem: str, bench: str) -> Path:
    """Member file of ``stem`` in ``part`` (joint-base FAS: the csp059 name)."""
    if bench == "fas" and stem in JOINT_FAS:
        stem = JOINT_FAS[stem]
    return part.folder / f"{stem}.tsv"


def part_keys(part: Part, table_keys: pl.DataFrame, file_keys: pl.Series, new: set[str]) -> pl.DataFrame:
    """The table keys this part provides (``key`` column), in table order."""
    k = table_keys.filter(pl.col("key").is_in(file_keys.implode()))
    if part.rows == "old":
        k = k.filter(~pl.col("key").is_in(list(new)))
    elif part.rows == "new":
        k = k.filter(pl.col("key").is_in(list(new)))
        assert k.height == len(new), (part.folder, k.height, len(new))
    return k


def load_part(bench: str, arm: Arm, part: Part, keys: pl.DataFrame, new: set[str]) -> pl.DataFrame:
    """One part of an arm on its keys: key, ens, dP_donor, dP_acceptor, members (all text)."""
    frames = {}
    for stem, _ in arm.members:
        path = member_path(part, stem, bench)
        f = read_tsv_str(path).rename({part.key: "key"})
        assert f["key"].is_unique().all(), path
        frames[stem] = f
    k = part_keys(part, keys, frames[arm.members[0][0]]["key"], new)
    out = k
    site = {}
    for stem, suffix in arm.members:
        f = k.join(frames[stem], on="key", how="left", validate="1:1", maintain_order="left")
        assert f.select("score", *SITE).null_count().sum_horizontal().item() == 0, (part.folder, stem)
        site[stem] = {c: f[c].cast(pl.Float64).to_numpy() for c in SITE}
        if part.ens == "sites":  # compute_fas.load_arm: the member's own Σ (ALT − REF)
            s = f.select(((pl.col("donor_alt").cast(pl.Float64) - pl.col("donor_ref").cast(pl.Float64))
                          + (pl.col("acceptor_alt").cast(pl.Float64) - pl.col("acceptor_ref").cast(pl.Float64)))
                         .alias("score"))
            out = out.with_columns(as_text(s)["score"].alias(suffix))
        else:
            out = out.with_columns(f["score"].alias(suffix))
    mean = {c: np.mean([site[s][c] for s, _ in arm.members], axis=0) for c in SITE}
    dp = pl.DataFrame({"dP_donor": mean["donor_alt"] - mean["donor_ref"],
                       "dP_acceptor": mean["acceptor_alt"] - mean["acceptor_ref"]})
    if part.ens == "file":
        path = part.folder / f"{arm.ens_stem}.tsv"
        e = read_tsv_str(path, columns=[part.key, "score"]).rename({part.key: "key"})
        ens = k.join(e, on="key", how="left", validate="1:1", maintain_order="left")["score"]
        assert ens.null_count() == 0, path
    elif part.ens == "mean":  # compute_pr.csp043_mean
        stacked = pl.concat([read_tsv_str(member_path(part, s, bench)).select(
            pl.first().alias("key"), pl.col("score").cast(pl.Float64)) for s, _ in arm.members])
        m = (stacked.join(k, on="key", how="semi").group_by("key")
             .agg(pl.col("score").mean(), pl.len().alias("n")))
        assert m.height == k.height and (m["n"] == len(arm.members)).all(), part.folder
        ens = as_text(k.join(m, on="key", how="left", validate="1:1", maintain_order="left"))["score"]
    else:  # sites: compute_fas.load_arm's ensemble
        ens = as_text(dp.select((pl.col("dP_donor") + pl.col("dP_acceptor")).alias("score")))["score"]
    for c in ("dP_donor", "dP_acceptor"):
        dp = as_text(dp, c)
    LOGGER.info("  part %s (%s rows, ens %s, %s keys): %s rows", rel_source(part.folder), part.rows, part.ens,
                part.key, f"{k.height:,}")
    return out.with_columns(ens.alias("ens"), dp["dP_donor"], dp["dP_acceptor"])


def build(bench: str, table: pl.DataFrame, new: set[str]) -> tuple[pl.DataFrame, dict[str, str]]:
    """The controls table in ``table`` order and the source of each arm (provenance log)."""
    key = table.columns[0]
    keys = table.select(pl.col("variant_id" if bench == "fas" else key).alias("key"))  # the scorers' key
    out = table.select(key)
    origin = {}
    for name, arm in ARMS.items():
        parts = novel_parts(bench) if arm.matched else joint_parts(bench)
        LOGGER.info("%s %s: %d part(s)", bench, name, len(parts))
        got = pl.concat([load_part(bench, arm, p, keys, new) for p in parts])
        assert got["key"].is_unique().all(), f"{name}: parts overlap"
        got = keys.join(got, on="key", how="left", validate="1:1", maintain_order="left")
        assert got.null_count().sum_horizontal().item() == 0, f"{name}: {got['ens'].null_count()} rows without a score"
        out = out.with_columns(got["ens"].alias(name), got["dP_donor"].alias(f"{name}.dP_donor"),
                               got["dP_acceptor"].alias(f"{name}.dP_acceptor"),
                               *[got[s].alias(f"{name}.{s}") for _, s in arm.members])
        origin[name] = " + ".join(rel_source(p.folder) for p in parts)
    scores = list(ARMS)
    persite = [f"{a}.dP_{s}" for a in ARMS for s in ("donor", "acceptor")]
    members = [f"{a}.{s}" for a, arm in ARMS.items() for _, s in arm.members]
    return out.select(key, *scores, *persite, *members), origin


def write_fidelity(fid: Fidelity, path: Path) -> None:
    """Write the rows of ``fid`` to ``path``; raise if a gated row exceeds its tolerance."""
    df = pl.DataFrame(fid.rows, schema={c: pl.String for c in Fidelity.COLUMNS})
    write_tsv(df, path)
    reread_equal(path, df)
    over = pl.col("abs_diff").cast(pl.Float64) > pl.col("tolerance").cast(pl.Float64)
    bad = df.filter(over & (pl.col("gated") == "true"))
    assert bad.is_empty(), f"fidelity FAIL ({bad.height} rows):\n{bad}"
    gated = df.filter(pl.col("gated") == "true")["abs_diff"].cast(pl.Float64)
    LOGGER.info("fidelity %s: %d rows PASS (max |d| of %d gated rows %.3g; %d logged rows over tolerance)",
                path.name, df.height, gated.len(), gated.max(), df.filter(over & (pl.col("gated") == "false")).height)


def checks(bench: str, table: pl.DataFrame, df: pl.DataFrame, fid: Fidelity) -> None:
    """ens = member mean, per-site sum, OpenSplice caches, Supplementary Table 1 / members metrics."""
    f = {c: df[c].cast(pl.Float64).to_numpy() for c in df.columns[1:]}
    for name, arm in ARMS.items():
        mean = np.mean([f[f"{name}.{s}"] for _, s in arm.members], axis=0)
        fid.add("controls_ens_member_mean", name, "max |ens - mean(members)|", df.height,
                float(np.abs(f[name] - mean).max()), 0.0, None, tol=TOL)
        fid.add("controls_per_site_sum", name, "max |dP_donor + dP_acceptor - ens|", df.height,
                float(np.abs(f[f"{name}.dP_donor"] + f[f"{name}.dP_acceptor"] - f[name]).max()), 0.0, None,
                tol=COPY_TOL)
    if bench == "opensplice":  # the compute's opensplice_lab caches (variant_id, score)
        for name, arm in ARMS.items():
            for stem, col in ((arm.ens_stem, name), *((s, f"{name}.{x}") for s, x in arm.members)):
                path = LAB_CACHE[name] / f"{stem}.tsv"
                if not path.exists():  # joint-base members: no cache (the compute reads the ensemble)
                    continue
                c = pl.read_csv(path, separator="\t", schema_overrides={"score": pl.Float64})
                j = df.select("variant_id", pl.col(col).cast(pl.Float64).alias("x")).join(
                    c, on="variant_id", how="left", validate="1:1")
                assert j.height == c.height == df.height and j["score"].null_count() == 0, path
                fid.add("controls_lab_cache", col, "max |score - opensplice_lab cache|", df.height,
                        float((j["x"] - j["score"]).abs().max()), 0.0, path, tol=0.0)
    ds = BENCH_NAME[bench]
    five = pl.read_csv(FIVE, separator="\t").filter(pl.col("dataset") == ds)
    mem = pl.read_csv(MEMBERS_TSV, separator="\t").filter(pl.col("dataset") == ds)
    for name, arm in ARMS.items():
        ref = five.filter(pl.col("model") == arm.ens_stem)
        fid.add("controls_supp_table1", name, f"{ds} {ref['metric'].item()}", df.height,
                fig2d_metric(bench, table, f[name]), float(ref["value"].item()), FIVE, tol=TOL)
        if arm.matched:
            short = arm.ens_stem.removeprefix("spliceai.").removesuffix(".ens")  # members.tsv: novmrnaFT.m1
            for _, s in arm.members:
                fid.add("controls_members", f"{name}.{s}", f"{ds} {mem['metric'].item()}", df.height,
                        fig2d_metric(bench, table, f[f"{name}.{s}"]), float(mem[f"{short}.{s}"].item()),
                        MEMBERS_TSV, tol=TOL)


def main() -> None:
    """CLI entry point: build, write, re-read and gate one benchmark."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", required=True, choices=list(BENCH_NAME))
    p.add_argument("--data-dir", required=True, help="data/ folder (reads predictions/<benchmark>.tsv.gz)")
    p.add_argument("--fidelity-dir", required=True, help="folder of the fidelity tables")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    bench, data = args.benchmark, expand(args.data_dir)
    release = data / f"predictions/{bench}.tsv.gz"
    labels = {"opensplice": ["delta_psi_pct"], "vexseq": ["delta_psi_pct"], "fas": ["variant_id", "psi"],
              "mfass": ["sdv"], "mapsy": ["fig2d_ed7_set", "esm_consistent"]}[bench]
    head = pl.read_csv(release, separator="\t", n_rows=0).columns
    table = read_tsv_str(release, columns=[head[0], *labels]).select(head[0], *labels)
    LOGGER.info("%s: %s rows, key %s (from %s)", bench, f"{table.height:,}", head[0], release)
    new = set(read_tsv_str(EXCLUDED).filter(pl.col("dataset") == bench)["id"])  # csp043 rows
    out, origin = build(bench, table, new)
    for name, src in origin.items():
        LOGGER.info("source %s: %s", name, src)
    assert out[out.columns[0]].equals(table[head[0]]), "key column != the release table's"
    assert out.null_count().sum_horizontal().item() == 0 and all(t == pl.String for t in out.dtypes)
    path = data / f"predictions/controls.{bench}.tsv.gz"
    write_tsv_gz(out, path)
    back = reread_equal(path, out)
    fid = Fidelity(bench)
    checks(bench, table, back, fid)
    write_fidelity(fid, expand(args.fidelity_dir) / f"controls.{bench}.tsv")
    LOGGER.info("%s DONE (%.1f s)", bench, time.time() - t0)


if __name__ == "__main__":
    main()
