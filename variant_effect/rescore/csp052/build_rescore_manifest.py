#!/usr/bin/env python3
"""csp052: build the exact-site re-score manifest from the stored ±3 runs' logged CLI lines.

For every in-scope stored prediction file (FT pairs: Pangolin LORIS, AlphaGenome-16k base /
decFT, SpliceTransformer base / fullFT, SpliceBERT lab-scorer base / LORIS; see ``TARGETS``)
this finds the scorer command that wrote it (a ``CLI: ...`` line in a log under ``LOG_ROOTS``,
matched on the ``--out-tsv`` path), and emits a manifest row with:

* the stored file, its source log, the logged CLI (verbatim) and its timestamp;
* every input it uses (scorer, checkpoint(s), refined table, genome h5) with lab0 md5;
* the new command = the logged command with ``--site-halfwidth 0`` and ``--out-tsv`` redirected
  to ``$W/scores/<set>/<arm>/preds/[shards/]<same file name>``; everything else unchanged,
  except OpenSplice's ``--refined`` -> the csp052-corrected table (``OS_FIXED``, GNAO1_e2
  donor) and its arm ``exact.csp052`` (csp049's ``exact`` files stay as they are).

Multi-checkpoint CLIs (one call, N ``--ckpt`` / N ``--out-tsv``) are reduced to the single
member's pair. Smoke runs (``--limit``) are ignored. If several non-smoke CLIs wrote the same
file, they must agree on every argument except ``--num-workers`` (else the row is flagged
``AMBIGUOUS``); the latest is used. A stored file with no CLI is flagged ``NO_CLI``.

Usage (lab0):
    python build_rescore_manifest.py [--out rescore/manifest.tsv] [--no-md5]

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import re
import shlex
import socket
import sys
import time
from pathlib import Path

logger = logging.getLogger("csp052.manifest")

HERE = Path(__file__).resolve().parent                     # $W/rescore
W = HERE.parent                                            # csp049.exact_site_readout
C = Path("/data1/Documents/cisplice/cisplice")
A = C / "analysis/spliceai-pangolin_FT"
AN = C / "analysis"
M = Path("/data1/Documents/cisplice/cisplice-manuscript/figures")
FIG = M / "fig2_mfass_vexseq_mapsy"
SB40 = AN / "splicebert_ft/csp040.mlm-mrna-lncrna-ft/preds_lab"
PL = "pangolin.lncrnaFT.r[1-3]t[0246]"
AGS = ("ag.base.S16384", "ag.decFT.lr5e-4.S16384")

# (set, group, glob of stored files). Shard globs: the stored shard files the CLIs wrote.
TARGETS: list[tuple[str, str, str]] = [
    # --- SpliceAI base / LORIS: OpenSplice only (csp049 scored them on the GNAO1_e2-misannotated
    #     table; csp052 re-scores the full sets on the corrected one into exact.csp052)
    *[(s, f"spliceai.{fam}", f"{A}/mpra-eval/eval_{d}/preds/spliceai.{fam}.m[1-5].tsv")
      for s, d in (("opensplice_snv", "opensplice"), ("opensplice_del", "opensplice_del"))
      for fam in ("base", "lncrnaFT")],
    # --- Pangolin LORIS (12 members, SMV / skill / insertion wrapper, torch env)
    ("opensplice_snv", "pangolin.lncrnaFT", f"{A}/mpra-eval/eval_opensplice/preds/{PL}.tsv"),
    ("opensplice_del", "pangolin.lncrnaFT", f"{A}/mpra-eval/eval_opensplice_del/preds/{PL}.tsv"),
    ("mfass", "pangolin.lncrnaFT", f"{A}/mpra-eval/eval_mfass/preds/{PL}.tsv"),
    ("mfass_g37", "pangolin.lncrnaFT", f"{FIG}/data/scores/full_set/mfass/preds/{PL}.tsv"),
    ("vexseq_snv", "pangolin.lncrnaFT",
     f"{A}/performance-by-variant-type/results/vexseq/predictions/raw_csp001/{PL}.tsv"),
    ("vexseq_del", "pangolin.lncrnaFT", f"{A}/mpra-eval/eval_vexseq_del/preds/{PL}.tsv"),
    ("vexseq_g2", "pangolin.lncrnaFT", f"{FIG}/data/scores/full_set/vexseq/preds/{PL}.tsv"),
    ("mapsy", "pangolin.lncrnaFT", f"{FIG}/data/scores/mapsy/members/{PL}.tsv"),
    # --- AlphaGenome-16k base / decFT (SMV, alphagenome env)
    *[("opensplice_snv", m, f"{AN}/alphagenome_ft/mpra-eval/eval_opensplice/preds/shards/{m}.snv.?of4.tsv") for m in AGS],
    *[("opensplice_del", m, f"{AN}/alphagenome_ft/mpra-eval/eval_opensplice/preds/shards/{m}.indel.?of4.tsv") for m in AGS],
    *[("mfass", m, f"{AN}/alphagenome_ft/mpra-eval/eval_mfass/preds/shards/{m}.snv.0of1.tsv") for m in AGS],
    *[("vexseq_snv", m, f"{AN}/alphagenome_ft/mpra-eval/eval_vexseq/preds/shards/{m}.snv.0of1.tsv") for m in AGS],
    ("vexseq_del", "ag.base.S16384", f"{FIG}/data/scores/vexseq_del/preds/ag.base.S16384.*.tsv"),
    ("vexseq_del", "ag.decFT.lr5e-4.S16384", f"{FIG}/data/scores/vexseq_del_ft/preds/ag.decFT.lr5e-4.S16384.*.tsv"),
    *[("mfass_g37", m, f"{FIG}/data/scores/full_set/mfass/preds/{m}.tsv") for m in AGS],
    *[("vexseq_g2", m, f"{FIG}/data/scores/full_set/vexseq/preds/{m}.tsv") for m in AGS],
    ("mapsy", "ag.base.S16384", f"{FIG}/data/scores/mapsy/members/ag.base.S16384.tsv"),
    ("mapsy", "ag.decFT.lr5e-4.S16384",
     f"{M}/extended_fig_alphagenome_ft/data/scores/mapsy/members/ag.decFT.lr5e-4.S16384.tsv"),
    # --- SpliceTransformer base / fullFT (SMV, splicetransformer env)
    ("opensplice_snv", "spt.base", f"{AN}/sptransformer_ft/mpra-eval/eval_opensplice/preds/shards/spt.base.snv.?of4.tsv"),
    ("opensplice_del", "spt.base", f"{AN}/sptransformer_ft/mpra-eval/eval_opensplice/preds/shards/spt.base.indel.?of4.tsv"),
    ("mfass", "spt.base", f"{AN}/sptransformer_ft/mpra-eval/eval_mfass/preds/shards/spt.base.snv.0of1.tsv"),
    ("vexseq_snv", "spt.base", f"{AN}/sptransformer_ft/mpra-eval/eval_vexseq/preds/shards/spt.base.snv.0of1.tsv"),
    *[(s, "spt.fullFT.lr1e-4",
       f"{AN}/sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/mpra-eval/eval_{d}/preds/shards/spt.fullFT.lr1e-4.{sub}.{n}.tsv")
      for s, d, sub, n in (("opensplice_snv", "opensplice", "snv", "?of4"),
                           ("opensplice_del", "opensplice", "indel", "?of4"),
                           ("mfass", "mfass", "snv", "0of1"), ("vexseq_snv", "vexseq", "snv", "0of1"))],
    ("vexseq_del", "spt.base", f"{FIG}/data/scores/vexseq_del/preds/spt.base.*.tsv"),
    ("vexseq_del", "spt.fullFT.lr1e-4", f"{FIG}/data/scores/vexseq_del_ft/preds/spt.fullFT.lr1e-4.*.tsv"),
    *[(s, m, f"{FIG}/data/scores/full_set/{d}/preds/{m}.tsv")
      for s, d in (("mfass_g37", "mfass"), ("vexseq_g2", "vexseq")) for m in ("spt.base", "spt.fullFT.lr1e-4")],
    ("mapsy", "spt.base", f"{AN}/mapsy_benchmark/preds/members/spt.base.tsv"),
    ("mapsy", "spt.fullFT.lr1e-4", f"{FIG}/data/scores/mapsy/members/spt.fullFT.lr1e-4.tsv"),
    # --- SpliceBERT lab scorer (base = GTEx / mlm-mrna-ft, LORIS = mlm-mrna-lncrna-ft)
    ("vexseq_snv", "splicebert.base", f"{FIG}/data/scores/vexseq_splicebert/members/splicebert.base.20??.snv.tsv"),
    ("vexseq_del", "splicebert.base", f"{FIG}/data/scores/vexseq_splicebert/members/splicebert.base.20??.deletions.tsv"),
    ("vexseq_snv", "splicebert.lncrna", f"{SB40}/vexseq_snv/splicebert.mlm-mrna-lncrna-ft.20??.tsv"),
    ("vexseq_del", "splicebert.lncrna", f"{SB40}/vexseq_del/splicebert.mlm-mrna-lncrna-ft.20??.tsv"),
    ("mapsy", "splicebert.base", f"{SB40}/mapsy/splicebert.mlm-mrna-ft.20??.tsv"),
    ("mapsy", "splicebert.lncrna", f"{SB40}/mapsy/splicebert.mlm-mrna-lncrna-ft.20??.tsv"),
    ("vexseq_g2", "splicebert.base", f"{FIG}/data/scores/full_set/vexseq/preds/splicebert.base.20??.tsv"),
    ("vexseq_g2", "splicebert.lncrna", f"{FIG}/data/scores/full_set/vexseq/preds/splicebert.mlm-mrna-lncrna-ft.20??.tsv"),
]

# folders whose *.log / slurm*.out hold the CLI lines (searched recursively)
LOG_ROOTS: list[Path] = [
    A / "mpra-eval", A / "performance-by-variant-type/results/vexseq",
    AN / "alphagenome_ft/mpra-eval", AN / "sptransformer_ft/mpra-eval",
    AN / "sptransformer_ft/csp045.sptransformer_lncRNA_LoRA-full/mpra-eval",
    AN / "mapsy_benchmark", SB40, FIG / "data/scores", M / "extended_fig_alphagenome_ft/data/scores",
]

# OpenSplice: the csp052-corrected table (GNAO1_e2 donor from OpenSplice's metadata; see
# ../inputs/make_fixed_refined.py). Both logged forms of the original path map to it.
OS_FIXED = W / "inputs/opensplice.refined.GRCh38.csp052.tsv"
OS_ORIG = {"/data1/Documents/cisplice/cisplice-data/data/benchmark-MPRA/opensplice.refined.GRCh38.tsv",
           "/data1/Documents/cisplice/cisplice/data/benchmark-MPRA/opensplice.refined.GRCh38.tsv"}
OUT_ARM = {"opensplice_snv": "exact.csp052", "opensplice_del": "exact.csp052"}  # else "exact"
# a stored file whose log line is interleaved with a concurrent run (no own CLI line):
# rebuilt from a sibling row's CLI + the file's own "wrote ... (ckpt=...)" line
RECONSTRUCT = {f"{FIG}/data/scores/full_set/mfass/preds/spt.base.tsv": (
    f"{FIG}/data/scores/full_set/mfass/preds/spt.fullFT.lr1e-4.tsv",
    "/data1/Documents/cisplice/cisplice/analysis/sptransformer_ft/init/sptransformer.frozen.init.pt",
    "score_1models_20261031-174258.log: 'wrote .../spt.base.tsv (ckpt=.../init/sptransformer.frozen.init.pt'"
    " + provenance window=1000 flank=4000 site_halfwidth=3")}

ENV_BY_GROUP = {"spliceai.base": "torch", "spliceai.lncrnaFT": "torch", "pangolin.lncrnaFT": "torch", "splicebert.base": "torch", "splicebert.lncrna": "torch",
                "ag.base.S16384": "alphagenome", "ag.decFT.lr5e-4.S16384": "alphagenome",
                "spt.base": "splicetransformer", "spt.fullFT.lr1e-4": "splicetransformer"}
IGNORE_FLAGS = {"--num-workers"}   # may differ between duplicate CLIs of one file
EMPTY_OK = {"--snv-filter-col"}    # string flags that may be logged with an empty value
CLI_RE = re.compile(r"^(\S+ \S+?)(?:,\d+)? \S+ CLI: (.*)$")


def norm(p: str, cwd: str | None = None) -> str:
    """Map a logged path to lab0 (randi / home form -> /data1/Documents); relative -> cwd."""
    if cwd and p and not p.startswith("/") and ("/" in p or p.endswith((".pt", ".tsv", ".h5"))):
        p = os.path.join(cwd, p)
    return re.sub(r"^/home/kenchen/Documents/", "/data1/Documents/", p)


def guess_cwd(log: Path, rel_outs: list[str]) -> str | None:
    """The log's nearest ancestor under which the CLI's relative --out-tsv paths exist."""
    for anc in log.parents:
        if all((anc / o).exists() for o in rel_outs):
            return str(anc)
        if anc == AN:
            break
    return None


def parse_cli(text: str) -> tuple[str, list[tuple[str, list[str]]]]:
    """Split a CLI string into (script, [(flag, values), ...]) preserving order."""
    tok = shlex.split(text)
    script, opts, cur = tok[0], [], None
    for t in tok[1:]:
        if t.startswith("--"):
            if "=" in t:
                f, v = t.split("=", 1)
                opts.append((f, [v])); cur = None
            else:
                opts.append((t, [])); cur = opts[-1]
        elif cur is not None:
            cur[1].append(t)
        else:
            script += " " + t  # positional; not expected
    return script, opts


def index_clis() -> dict[str, list[dict]]:
    """out-tsv (lab0 path) -> list of {ts, log, script, opts, member index}."""
    idx: dict[str, list[dict]] = {}
    n_files = n_cli = 0
    for root in LOG_ROOTS:
        for p in sorted(root.rglob("*")):
            if not p.is_file() or not (p.suffix == ".log" or p.name.startswith("slurm")):
                continue
            n_files += 1
            seen = set()
            with open(p, errors="replace") as fh:
                for line in fh:
                    if " CLI: " not in line:
                        continue
                    m = CLI_RE.match(line.rstrip("\n"))
                    if not m or m.group(2) in seen:
                        continue
                    seen.add(m.group(2))
                    try:
                        script, opts = parse_cli(m.group(2))
                    except ValueError:
                        continue
                    d = dict(opts)
                    outs = d.get("--out-tsv", [])
                    rel = [o for o in outs if not o.startswith("/")]
                    cwd = guess_cwd(p, rel) if rel else None
                    n_cli += 1
                    for i, o in enumerate(outs):
                        rec = {"ts": m.group(1), "log": str(p), "script": script, "opts": opts,
                               "i": i, "n": len(outs), "raw": m.group(2), "cwd": cwd,
                               "logged_out": o}
                        idx.setdefault(norm(o, cwd), []).append(rec)
                        # basename key for files written elsewhere (randi scratch) then copied
                        idx.setdefault("BASENAME:" + Path(o).name, []).append(rec)
    logger.info("indexed %d CLI lines from %d log files; %d out paths", n_cli, n_files, len(idx))
    return idx


def member_opts(c: dict) -> list[tuple[str, list[str]]]:
    """Reduce a multi-member CLI to this member's single --ckpt / --out-tsv."""
    out = []
    for f, v in c["opts"]:
        if f in ("--ckpt", "--out-tsv", "--handle") and c["n"] > 1 and len(v) == c["n"]:
            v = [v[c["i"]]]
        out.append((f, list(v)))
    return out


def signature(opts: list[tuple[str, list[str]]]) -> str:
    return json.dumps([(f, [norm(x) for x in v]) for f, v in opts
                       if f not in IGNORE_FLAGS and f != "--out-tsv"])


_MD5: dict[str, str] = {}


def md5(path: str, enabled: bool) -> str:
    if not enabled:
        return "-"
    if path not in _MD5:
        p = Path(path)
        if not p.is_file():
            _MD5[path] = "MISSING"
        else:
            h = hashlib.md5()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""):
                    h.update(b)
            _MD5[path] = h.hexdigest()
    return _MD5[path]


def nrows(path: Path) -> int:
    with open(path, "rb") as fh:
        return sum(1 for _ in fh) - 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "manifest.tsv")
    ap.add_argument("--no-md5", action="store_true", help="skip input md5 (fast dry run)")
    args = ap.parse_args()
    t0 = time.time()
    logger.info("CLI: %s", " ".join(sys.argv))
    logger.info("host=%s cwd=%s", socket.gethostname(), os.getcwd())

    idx = index_clis()
    rows, bad = [], 0
    for ds, group, pat in TARGETS:
        files = sorted(glob.glob(pat))
        if not files:
            logger.error("no stored files: %s %s %s", ds, group, pat); bad += 1
            rows.append({"set": ds, "group": group, "member": "-", "stored": pat, "status": "NO_FILE"})
            continue
        for f in files:
            cands = [c for c in idx.get(f, []) if "--limit" not in dict(c["opts"])]
            match = "path"
            if not cands:  # copied file: same basename, log inside the target's score folder
                folder = Path(f).parent.parent
                cands = [c for c in idx.get("BASENAME:" + Path(f).name, [])
                         if "--limit" not in dict(c["opts"]) and Path(c["log"]).is_relative_to(folder)]
                match = "basename"
            row = {"set": ds, "group": group, "member": Path(f).stem, "stored": f,
                   "stored_rows": nrows(Path(f)), "env": ENV_BY_GROUP[group], "match": match}
            if not cands and f in RECONSTRUCT:
                sib, ckpt, why = RECONSTRUCT[f]
                base = [c for c in idx.get("BASENAME:" + Path(sib).name, [])
                        if Path(c["log"]).is_relative_to(Path(f).parent.parent)]
                cands = [{**c, "opts": [(fl, [ckpt] if fl == "--ckpt" else
                                         [str(Path(c["logged_out"]).with_name(Path(f).name))]
                                         if fl == "--out-tsv" else v) for fl, v in c["opts"]],
                          "raw": f"RECONSTRUCTED from {Path(sib).name}'s CLI; {why}"}
                         for c in base if "--limit" not in dict(c["opts"])]
                match = "reconstructed"; row["match"] = match
            if not cands:
                row["status"] = "NO_CLI"; bad += 1; rows.append(row)
                logger.error("NO_CLI %s", f); continue
            sigs = {signature(member_opts(c)) for c in cands}
            c = max(cands, key=lambda c: c["ts"])
            opts = member_opts(c)
            d = dict(opts)
            hw = d.get("--site-halfwidth", ["3"])[0]
            status = "OK" if len(sigs) == 1 else "AMBIGUOUS"
            if hw != "3":
                status = f"HW{hw}"
            if status == "OK" and match == "reconstructed":
                status = "RECONSTRUCTED"
            if status not in ("OK", "RECONSTRUCTED"):
                bad += 1; logger.error("%s %s (%d signatures)", status, f, len(sigs))
            shard = "/shards/" in f
            arm = OUT_ARM.get(ds, "exact")
            new_out = W / "scores" / ds / arm / "preds" / ("shards" if shard else "") / Path(f).name
            new_opts = [(fl, ([str(new_out)] if fl == "--out-tsv" else v)) for fl, v in opts
                        if fl != "--site-halfwidth"] + [("--site-halfwidth", ["0"])]
            script = c["script"].split()[0]
            cwd = c["cwd"]
            # relative paths -> absolute (lab0 form) so the new command is cwd-independent
            new_opts = [(fl, [norm(x, cwd) if fl in ("--ckpt", "--refined", "--genome-h5") else x
                              for x in v]) for fl, v in new_opts]
            # flags logged with an empty value ("--snv-filter-col  --window"): shlex drops the
            # empty token, so re-emit it explicitly (else argparse eats the next flag / errors)
            new_opts = [(fl, v if v or fl not in EMPTY_OK else [""]) for fl, v in new_opts]
            refined_fixed = False
            if ds in OUT_ARM:  # OpenSplice: corrected table
                for k, (fl, v) in enumerate(new_opts):
                    if fl == "--refined":
                        assert v[0] in OS_ORIG, f"unexpected OpenSplice table {v[0]} ({f})"
                        new_opts[k] = (fl, [str(OS_FIXED)]); refined_fixed = True
                assert refined_fixed, f"no --refined in {f}"
            ins = {"scorer": norm(script),
                   "ckpt": ",".join(norm(x, cwd) for x in d.get("--ckpt", [])),
                   "handle": ",".join(d.get("--handle", [])),
                   "refined": norm(d.get("--refined", ["-"])[0], cwd),
                   "genome": norm(d.get("--genome-h5", ["-"])[0])}
            row.update({
                "status": status, "n_cli": len(cands), "log": c["log"], "cli_ts": c["ts"],
                "cwd": cwd or "-",
                "window": d.get("--window", ["-"])[0], "shard": shard, **ins,
                "arm": arm, "refined_new": str(OS_FIXED) if refined_fixed else ins["refined"],
                "md5_scorer": md5(ins["scorer"], not args.no_md5),
                "md5_ckpt": ",".join(md5(norm(x), not args.no_md5) for x in d.get("--ckpt", [])) or "-",
                "md5_refined": md5(ins["refined"], not args.no_md5),
                "md5_genome": md5(ins["genome"], not args.no_md5),
                "new_out": str(new_out),
                "new_args": shlex.join([x for fl, v in new_opts for x in (fl, *v)]),
                "cli": c["raw"],
            })
            rows.append(row)

    cols = ["set", "group", "member", "status", "env", "stored", "stored_rows", "shard", "window",
            "match", "n_cli", "log", "cli_ts", "cwd", "scorer", "ckpt", "handle", "refined", "genome",
            "md5_scorer", "md5_ckpt", "md5_refined", "md5_genome", "arm", "refined_new",
            "md5_refined_new", "new_out", "new_args", "cli"]
    for r in rows:
        if "refined_new" in r:
            r["md5_refined_new"] = md5(r["refined_new"], not args.no_md5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    with open(args.out, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "-")) for c in cols) + "\n")
    logger.info("wrote %s: %d rows, %d not OK; elapsed %.1fs", args.out, len(rows), bad, time.time() - t0)
    return 1 if bad else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(main())
